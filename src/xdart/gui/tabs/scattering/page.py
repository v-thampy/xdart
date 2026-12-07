"""Public composition root for the context-qualified scattering workspace."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import stat
import time
from typing import Any, Callable
import weakref

from pyqtgraph.Qt import QtCore, QtWidgets

from xdart.modules.display_context import (
    BrowseContext,
    ContextKind,
    DisplaySelection,
    Viewer1DContext,
    Viewer1DState,
    Viewer2DContext,
    Viewer2DState,
)
from xrd_tools.core import FrameView, TwoDKind
from xrd_tools.core.scan import SourceSpec
from xrd_tools.session.intent_store import (
    IntentCommitAccepted,
    IntentFreezeAccepted,
    IntentRecaptureRequired,
    RunIntentStore,
    RunIntentSnapshot,
)
from xrd_tools.session.run_intent_profile import (
    PROCESS_PRIVATE_RUN_OPTIONS,
    dump_run_intent_profile,
    load_run_intent_profile,
)
from xrd_tools.session.run_configuration import (
    FrozenRunConfiguration,
    RunIntent,
    heavy_residency_choice,
)
from xrd_tools.reduction.provenance_config import jsonable_run_value
from xrd_tools.io.output_transaction import (
    StreamTerminal,
)
from xrd_tools.io.viewer_2d import Viewer2DArtifactCatalog, _stable_revision
from .results_notebook import results_notebook_text
from xrd_tools.session.readiness import EnergyScanRefused, Tool, tool_from_mode_text
from xrd_tools.session.display_logic import xye_prefix_for_unit
from xrd_tools.sources.selection import (
    DirectorySourceSpec,
    is_single_image_spec,
)
from xdart.utils.browse import browse_start_dir, remember_browse_path
from xdart.gui.widgets import file_dialogs
from xdart.gui.widgets.file_dialogs import MASK_FILTER, PONI_FILTER
from .advanced_editor import AdvancedSettingsDialog
from .point_images_editor import PointImagesSettings
from .adapters.browse_loader import BrowseLoader
from .adapters.external_operation import OperationSlot
from .batch_terminal_presentation import (
    FULL_READY,
    FULL_REFUSED,
    FULL_REQUESTED,
    PASS_THROUGH,
    QUALIFY,
    RETIRE,
    SELECT,
    BatchNavigationFacts,
    BatchTerminalDecision,
    BatchTerminalPresentation,
    BatchTerminalPresentationController,
)
from .browse_1d_display import (
    Browse1DDisplayRefusal,
    Browse1DReleaseDebt,
    prepare_browse_1d_display,
)
from .browse_1d_projection import (
    Browse1DBorrowBundle,
    Browse1DProjectionStatus,
)
from .browse_1d_target_plan import Browse1DTargetPlan
from .browse_values import (
    BrowseLoadOutcome,
    BrowseLoadRequest,
    BrowseLoadStatus,
    BrowseLoadTiming,
    LoadedBrowseCapture,
)
from .contracts import (
    AdmissionFailure,
    AdmissionReceipt,
    AdmissionReleased,
    AdmissionToken,
    RunExecutorPort,
    SourceCountScope,
    SourceObservation,
    SourcePort,
    SourceSelection,
)
from .context_controller import ContextController
from .context_projection import ContextProjection
from .authored_assets import (
    AuthoredAssetDialogCommand,
    AuthoredAssetDialogEffect,
    AuthoredAssetDialogIdentity,
    AuthoredAssetOwner,
    AuthoredAssetOwnerLifecycle,
    AuthoredAssetPhase,
    AuthoredAssetRefreshEffect,
    AuthoredAssetTransition,
)
from .controls_projection import (
    AdvancedSettingsValues,
    EditNoChange,
    EditRefusal,
    MASK_FILE,
    OUTPUT_MODE,
    PONI_FILE,
    PROJECT_ROOT,
    SOURCE_DIRECTORY,
    SOURCE_FILE,
    SOURCE_TYPE,
    reduce_advanced_settings,
    reduce_control_edit,
    project_controls,
)
from .controls_readiness import (
    ControlsReadinessProjection,
    SectionHeaderProjection,
)
from .controls_editing import project_output_request
from .coordinator import ScatteringCoordinator
from .detector_projection import detector_calibration_ready, detector_summary, poni_detector
from .display_values import (
    DisplayFrameKey,
    StandardDisplayPayload,
    StandardEventKind,
    StandardQuartileTiming,
    StandardRunEvent,
    StandardTerminalTiming,
    standard_event_is_valid,
)
from .display_retirement import DisplayRetirementReceipt
from .events import (
    BrowseCleanupPending,
    CleanupStatus,
    DurableFinal,
    ExecutionEnded,
    ExecutorClosed,
    FatalExecution,
    LifecycleStatus,
    LifecycleResult,
    OwnersClosed,
    RunIdentity,
    detach_exception,
    detached_exception_strings,
)
from .experiment_authoring import (
    prepare_calibration_request, prepare_mask_request,
    resolve_calibration_executable,
    resolve_mask_executable,
)
from .external_tools import (
    ExternalNexusQualification,
    ExternalToolId,
    ExternalToolLaunchStatus,
    ExternalToolRegistry,
    external_tool_id,
    qualify_browsed_nexus,
)
from .shell_projection import (
    ScientificPreferences,
    share_plot_axis_for_image,
)
from .scientific_axes import (
    native_1d_plot_axis,
    resolve_gi_display_axes,
    resolve_norm_presentation,
    resolve_standard_display_axes,
    shown_slice_pin,
    slice_pins_for_plot_axis as _slice_pins_for_plot_axis,
)
from .scientific_plot_options import waterfall_should_be_active
from .scientific_preferences import scientific_preference_updates
from .shell_values import (
    ALL_FRAMES_PLOT_MODES,
    ArtifactProgress,
    DirectoryFileProgress,
    new_frames_note,
    FrameNavigationProjection,
    FrameSelectionIntent,
    ProgressProjection,
    ShellCommand,
    ShellCommandKind,
)
from .shell_widgets import (
    experiment_header_projection,
    processing_header_projection,
    project_header_projection,
)
from .source_view import SourceStatusView
from .performance_diagnostics import (
    PerformanceDiagnosticsDialog,
    PerformanceDiagnosticsValues,
    performance_diagnostics_are_defaults,
    performance_diagnostics_error,
)
from .operation_values import (
    OperationContextStamp, OperationIdentity,
    OperationTerminalStatus, OperationUpdate,
)
from .metadata_operations import (
    MetadataDialogIdentity,
    MetadataDisposition,
    MetadataLifecycle,
    MetadataOperationOwner,
    MetadataProcess,
    MetadataRequest,
)
from .presentation_background import (DisplayBackgroundTransferReceipt,
    PresentationBackgroundOwner, prepare_background_plan)
from .start_outcomes import (
    RecoveryFailure,
    StartCapture,
    StartClosed,
    StartFailed,
    StartLaunched,
    StartRecaptureRequired,
    StartRefusal,
    StartRefused,
    executor_closed_is_valid,
)
from .start_pipeline import StartPipeline
from .output_preflight import native_int_reduction_plan
from xrd_tools.session.readiness import GI_COMPANION_MODES_2D_ARG
from .state_machine import RunPhase
from .source_selection import (
    SourceSelectionTransition,
    SourceObservationWake,
    SourceRefreshEffect,
    SourceSelectionOwner,
    SourceStatusDirective,
)
from .processed_browser import (
    BrowserCatalogRequest,
    BrowserCatalogWake,
    BrowserRefreshEffect,
    ProcessedBrowserOwner,
    ProcessedBrowserTransition,
    ReintegrateSuccessorAdoption,
    ReintegrateSuccessorDirective,
    ReintegrateSuccessorPhase,
    TerminalBrowseHandoff,
    TerminalBrowsePaintReceipt,
    TerminalBrowsePaintRequest,
    TerminalBrowsePresentation,
    TerminalPaintMode,
    TerminalRebindAuthorization,
)
from .workspace_shell import ScatteringWorkspaceShell
from .workspace_operations import (
    WorkspaceOperationOwner,
    WorkspaceRefreshEffect,
)


_LOG = logging.getLogger(__name__)


@dataclass(slots=True)
class _ClickBrowsePerf:
    """One click open's timing under XDART_PERF (BROWSE-CLICK-128): the request identity and floats only."""

    request: BrowseLoadRequest
    started_at: float
    worker: BrowseLoadTiming | None = None
    first_trace_s: float | None = None
    image_s: float | None = None


def _click_perf_enabled() -> bool:
    return bool(os.environ.get("XDART_PERF"))


def _log_click_perf(perf: _ClickBrowsePerf, endpoint: str, seconds: float) -> None:
    """One endpoint of one click, with the loader's own stage times; logging never changes behaviour."""
    worker = perf.worker
    try:
        _LOG.info(
            "[PERF-BROWSE-CLICK] source=%s token=%s generation=%d records=%d | click→%s=%.3fs | worker=%.3fs "
            "seal=%.3fs scan-open=%.3fs record-iteration=%.3fs presentation-read=%.3fs context-build=%.3fs",
            perf.request.source_path, perf.request.token, perf.request.load_generation, worker.record_count,
            endpoint, seconds, worker.worker_total_s, worker.initial_seal_s, worker.scan_open_s,
            worker.record_iteration_s, worker.presentation_read_s, worker.context_build_s,
        )
    except Exception:
        pass
_LIVE_EVENT_DRAIN_INTERVAL_MS = 125
_DEFAULT_LIVE_PLOT_INTERVAL_MS = 250
_LIVE_PLOT_INTERVAL_ENV = "XDART_LIVE_PLOT_INTERVAL_MS"
_UNSAFE_UNFUNDED_STAGING_ENV = (
    "XDART_UNSAFE_UNFUNDED_STAGING_DIAGNOSTIC"
)
_UNSAFE_UNFUNDED_STAGING_KEY = (
    "_post_g2_unfunded_staging_diagnostic_v1"
)
#: Config ▸ Performance Diagnostics' private Run options (the profile codec never writes them)
_NEXUS_ONLY_PERFORMANCE_KEYS = PROCESS_PRIVATE_RUN_OPTIONS
_BROWSER_CATALOG_REFRESH_INTERVAL_MS = 1500
#: The display preferences whose edit lets an Int background go, since they change what its values mean: a 1-D
#: one's normalization (the quantity drawn), a 2-D one's image axis (the map's axes). Explicitly pinning a slice
#: also clears a 1-D background. Every other edit keeps it, as a frame, scan or file choice does. It follows each
#: pattern on its native bins, so another plot axis of one quantity keeps it (LIVE-1218-VIEWER2D-BG).
_BACKGROUND_GRID_FIELDS = {
    "integrated_1d": frozenset({"norm_channel"}),
    "integrated_2d": frozenset({"image_axis"}),
}
_DEFERRED_DELETE_RETRY_INTERVAL_MS = 25
# A failed Run whose cleanup was still pending at its end is closed again this often (_settle_failed_cleanup), and
# given up once its retries have failed this long (_give_up_failed_cleanup).
_FAILED_CLEANUP_RETRY_S = 1.0
_FAILED_CLEANUP_GIVE_UP_S = 10.0
# A Run's end waits for the view to draw the frames it selected but had not drawn (_hold_terminal_for_paint): it goes
# on once all are drawn or refused, once a second passes in which none was drawn, or after the ceiling.
_TERMINAL_PAINT_STALL_S = 1.0
_TERMINAL_PAINT_HOLD_S = 30.0


@dataclass(frozen=True, slots=True)
class _DeferredBrowseSelection:
    blocked_by: BrowseLoadRequest
    value: str
    is_directory: bool

    def __post_init__(self) -> None:
        if (
            type(self.blocked_by) is not BrowseLoadRequest
            or type(self.value) is not str
            or not self.value
            or type(self.is_directory) is not bool
        ):
            raise ValueError("deferred Browse selection is invalid")


# A scan opened while the shown scan's Browse cleanup is still settling (a preview, 1-D or slice read in flight) is
# refused by the controller (BrowseCleanupPending); the page keeps that click and opens it once the cleanup settles
# (ledger BROWSE-REOPEN-CLEANUP-PENDING; maintainer 2026-10-27, "Yes fix the refusal in 1.2.7"). Retries wait for the
# reads to finish, never come faster than the doubling interval, and give up with the refusal after the time limit.
_BROWSE_REOPEN_LIMIT_S = 10.0
_BROWSE_REOPEN_FIRST_RETRY_S = 0.25


@dataclass(frozen=True, slots=True)
class _DeferredBrowseReopen:
    value: str
    reopen: bool
    deadline: float
    next_attempt: float
    retry_interval: float
    refusal: str


def _browse_reopen_notice(value: str) -> str:
    return f"Opening {os.path.basename(value) or value} once the current scan finishes loading."


def _live_plot_interval_ms() -> int:
    try:
        value = int(os.environ.get(
            _LIVE_PLOT_INTERVAL_ENV,
            str(_DEFAULT_LIVE_PLOT_INTERVAL_MS),
        ))
    except (TypeError, ValueError):
        value = _DEFAULT_LIVE_PLOT_INTERVAL_MS
    return max(_LIVE_EVENT_DRAIN_INTERVAL_MS, value)


def _browse_perf_enabled() -> bool:
    return (
        bool(os.environ.get("XDART_PERF"))
        or os.environ.get("XDART_PERF_QUARTILES", "").strip() == "1"
    )


def _browse_1d_cache_retry_needed(
    status: Browse1DProjectionStatus | None,
    *,
    transient: bool,
) -> bool:
    """Only incomplete work or separately-owned transient custody can poll."""

    return bool(
        transient or status is Browse1DProjectionStatus.INCOMPLETE
    )


def _drop_nexus_only_performance_options(intent: object) -> None:
    """Keep XYE-only GUI intents free of private NeXus pipeline controls."""

    run_options = getattr(intent, "run_options", None)
    if type(run_options) is not dict:
        raise TypeError("run options must be one mutable mapping")
    for key in _NEXUS_ONLY_PERFORMANCE_KEYS:
        run_options.pop(key, None)


def _linearized_frame_selection(navigation, command: ShellCommand):
    if command.intent is FrameSelectionIntent.EXACT:
        return command.frames
    selected_ids = {id(frame) for frame in navigation.selected}
    operand_ids = {id(frame) for frame in command.frames}
    if command.intent is FrameSelectionIntent.TOGGLE_TRACE:
        selected_ids.symmetric_difference_update(operand_ids)
    elif command.intent is FrameSelectionIntent.REMOVE_TRACE_RANGE:
        selected_ids.difference_update(operand_ids)
    else:
        selected_ids.update(operand_ids)
    return tuple(
        frame for frame in navigation.frames if id(frame) in selected_ids
    )


def _source_selection_path(source: object) -> str:
    """Return the concrete browse pick represented by a source selection."""
    if type(source) is DirectorySourceSpec:
        return str(source.root)
    if type(source) is not SourceSpec:
        return ""
    selected = source.options.get("selected_file")
    return str(selected or source.uri)


def _directory_file_progress(
    event: StandardRunEvent,
) -> DirectoryFileProgress | None:
    if event.files_discovered <= 0:
        return None
    shown = event.files_shown  # reduced and shown, not yet durable: processed for the status, as frames go
    return DirectoryFileProgress(
        event.files_processed + shown,
        event.files_skipped,
        event.files_pending - shown,
        event.files_discovered,
        None if event.frames_new is None else event.frames_new + event.frames_new_shown,
        event.directory_notes,
    )


def _terminal_frame_signature(
    frame: DisplayFrameKey,
    canonical_by_artifact: dict[str, str],
) -> tuple[str, int] | None:
    canonical = canonical_by_artifact.get(frame.artifact)
    return (
        None
        if canonical is None
        else (canonical, frame.local_frame_label)
    )


def _native_plot_axis_for_run(
    value: RunIntent | FrozenRunConfiguration,
) -> str | None:
    """Resolve one editable or frozen run's native 1-D plot selector."""

    if type(value) not in {RunIntent, FrozenRunConfiguration}:
        return None
    semantic = (
        value.gi.mode_1d
        if value.gi.enabled
        else value.bai_1d_args.get("unit", "q_A^-1")
    )
    return native_1d_plot_axis(semantic)


@dataclass(frozen=True, slots=True)
class _AdmissionPageOwner:
    token: AdmissionToken
    releasing: bool = False
    release_receipt: AdmissionReleased | None = None
    admission_receipt: AdmissionReceipt | None = None
    retirement_receipt: DisplayRetirementReceipt | None = None
    retirement_applied: bool = False


@dataclass(frozen=True, slots=True)
class _NativePlotAxisTransition:
    origin_axis: str
    target_axis: str
    followed_origin: bool
    run_identity: RunIdentity | None = None


class _AuthoredAssetDialog(QtWidgets.QDialog):
    """One nonblocking confirmation surface shared by PONI and mask authoring."""

    acceptRequested = QtCore.Signal(str)
    chooseRequested = QtCore.Signal()
    cancelRequested = QtCore.Signal()

    def __init__(
        self, asset: str, paths: tuple[str, ...],
        parent: QtWidgets.QWidget,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("authoredAssetConfirmation")
        self.setWindowTitle(
            "Adopt detector calibration" if asset == "poni"
            else "Adopt detector mask"
        )
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._inert = False
        self._busy = False
        layout = QtWidgets.QVBoxLayout(self)
        label = QtWidgets.QLabel(
            "Select the exact authored PONI to adopt:"
            if asset == "poni" else
            "Select the exact authored mask to adopt:",
            self,
        )
        label.setToolTip("The newest valid file is selected; Accept adopts it for the next Run.")
        layout.addWidget(label)
        from xdart.gui.widgets.controls_panel import ActionButton, FormRow
        from xrd_tools.session.readiness import ControlAction, ControlActionSpec, SectionId
        # the shared Controls row and buttons (rule 14; 1.2.10 review M3 site 3)
        self.path_row = FormRow(label="File", path=("AuthoredAsset", asset), value="", kind="combo", parent=self)
        self.path_row.label.setMinimumWidth(0)
        self.paths = self.path_row.editor
        # A read-only editor keeps long paths scrollable/copyable in the selector.
        self.paths.setEditable(True)
        self.paths.lineEdit().setReadOnly(True)
        for path in paths:
            self.paths.addItem(path, path)
        if not paths:
            self.paths.addItem("No new valid authored file was found.", None)
        self._show_selected_path(self.paths.currentIndex())
        layout.addWidget(self.path_row)
        self.paths.currentIndexChanged.connect(self._show_selected_path)
        buttons = QtWidgets.QHBoxLayout()

        def button(text: str, tip: str) -> ActionButton:
            action = ActionButton(ControlActionSpec(ControlAction.PREVIEW, text, SectionId.EXPERIMENT), self)
            action.set_purpose_tooltip(tip)
            return action

        kind = "PONI" if asset == "poni" else "mask"
        self.accept_button = button("Accept", f"Adopt the selected {kind} for the next Run.")
        self.accept_button.setEnabled(bool(paths))
        self.choose_button = button("Choose Another…", f"Choose a different existing {kind} file.")
        self.cancel_button = button("Cancel", f"Close without adopting a {kind}; the current one stays.")
        buttons.addWidget(self.accept_button)
        buttons.addWidget(self.choose_button)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self.accept_button.clicked.connect(
            lambda: self.acceptRequested.emit(self.selected_path or "")
        )
        self.choose_button.clicked.connect(self.chooseRequested.emit)
        self.cancel_button.clicked.connect(self.reject)
        self.rejected.connect(self._emit_cancel)

    @property
    def selected_path(self) -> str | None:
        value = self.paths.currentData()
        return value if type(value) is str and value else None

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        enabled = not busy
        self.paths.setEnabled(enabled)
        self.accept_button.setEnabled(enabled and self.selected_path is not None)
        self.choose_button.setEnabled(enabled)
        self.cancel_button.setEnabled(enabled)

    def _show_selected_path(self, _index: int) -> None:
        selected = self.selected_path
        if selected:
            tip = f"Choose which authored file to adopt.\n{selected}"
        else:
            tip = "No new valid authored file was found. Choose another file to adopt."
        self.path_row.set_purpose_tooltip(tip)

    def close_inert(self) -> None:
        self._inert = True
        self._busy = False
        self.close()

    def reject(self) -> None:
        if self._busy and not self._inert:
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._busy and not self._inert:
            event.ignore()
            return
        super().closeEvent(event)

    def _emit_cancel(self) -> None:
        if not self._inert:
            self.cancelRequested.emit()


class ScatteringWorkspace(QtWidgets.QWidget):
    """One command owner around one passive shell and one context controller."""

    sourceSelectionRequested = QtCore.Signal(object)
    browseRequested = QtCore.Signal(object)
    toolRequested = QtCore.Signal(str)
    #: (page key, processing mode): open that page in that mode (Stitch 1D or 2D on the Stitch page)
    modeRequested = QtCore.Signal(str, str)
    noticeChanged = QtCore.Signal(str)
    _observationFinished = QtCore.Signal(object)
    _browserCatalogFinished = QtCore.Signal(object)

    def __init__(
        self,
        *,
        intents: RunIntentStore,
        lifecycle: ScatteringCoordinator,
        sources: SourcePort,
        executor: RunExecutorPort | None = None,
        viewer_1d_file_chooser: (
            Callable[[str], tuple[str, ...] | None] | None
        ) = None,
        viewer_2d_file_chooser: (
            Callable[[str], str | None] | None
        ) = None,
        browser_directory_chooser: (
            Callable[[str, str], str | None] | None
        ) = None,
        control_path_chooser: (
            Callable[[tuple[str, ...], str, str], str | None] | None
        ) = None,
        authoring_source_chooser: (
            Callable[[str, str], str | None] | None
        ) = None,
        source_selection_chooser: (
            Callable[
                [SourceSelection | None, str | None, str],
                SourceSelection | None,
            ]
            | None
        ) = None,
        advanced_settings_editor: (
            Callable[
                [RunIntentSnapshot],
                AdvancedSettingsValues | None,
            ]
            | None
        ) = None,
        profile_path_chooser: (
            Callable[[str, str], str | None] | None
        ) = None,
        results_notebook_chooser: Callable[[str], str | None] | None = None,
        external_tool_registry: ExternalToolRegistry | None = None,
        browse_clock: Callable[[], float] = time.monotonic,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not callable(browse_clock):
            raise TypeError("terminal Browse clock must be callable")
        if (
            external_tool_registry is not None
            and type(external_tool_registry) is not ExternalToolRegistry
        ):
            raise TypeError("external viewer registry must be exact")
        self.setObjectName("scatteringWorkspace")
        self._intents = intents
        self._lifecycle = lifecycle
        self._run_executor = executor
        self._external_tools = (
            ExternalToolRegistry()
            if external_tool_registry is None
            else external_tool_registry
        )
        self._external_nexus_refusal: (
            tuple[LoadedBrowseCapture, ExternalNexusQualification] | None
        ) = None
        self._pipeline = (
            StartPipeline(
                intents=intents,
                lifecycle=lifecycle,
                sources=sources,
                executor=executor,
            )
            if executor is not None
            else None
        )
        self._batch_terminal = BatchTerminalPresentationController()
        self._run_frame_seen = False
        self._retain_outgoing_display = False
        self._presentation_targets: deque[DisplayFrameKey] = deque(maxlen=1)
        self._presentation_run_identity: RunIdentity | None = None
        self._live_plot_interval_ms = _live_plot_interval_ms()
        self._last_live_plot_at: float | None = None
        self._scientific_repaint_pending = False
        self._waterfall_candidate_count = 0
        self._browse_1d_release_debt: Browse1DBorrowBundle | None = None
        #: Native patterns from the last accepted Browse 1-D paint, with its exact plan.
        self._browse_1d_detached: tuple[Browse1DTargetPlan, tuple[StandardDisplayPayload, ...]] | None = None
        self._browse_1d_refusal_notice = ""
        self._quartile_refresh_identity: RunIdentity | None = None
        self._quartile_refresh_seconds = [0.0, 0.0, 0.0, 0.0]
        self._browser_directory_chooser = (
            browser_directory_chooser
            if browser_directory_chooser is not None
            else self._choose_directory_dialog
        )
        self._viewer_2d_file_chooser = (
            viewer_2d_file_chooser if viewer_2d_file_chooser is not None
            else self._choose_viewer_2d_dialog
        )
        self._viewer_1d_file_chooser = (
            viewer_1d_file_chooser if viewer_1d_file_chooser is not None
            else self._choose_viewer_1d_dialog
        )
        self._control_path_chooser = control_path_chooser
        self._authoring_source_chooser = (
            authoring_source_chooser
            if authoring_source_chooser is not None
            else self._choose_authoring_source_dialog
        )
        self._source_selection_chooser = source_selection_chooser
        self._profile_path_chooser = (
            profile_path_chooser
            if profile_path_chooser is not None
            else self._choose_profile_path_dialog
        )
        self._results_notebook_chooser = (
            results_notebook_chooser
            if results_notebook_chooser is not None
            else self._choose_results_notebook_dialog
        )
        self._advanced_dialog: AdvancedSettingsDialog | None = None
        self.point_images = PointImagesSettings(self)
        self.point_images.restore_intent(intents.snapshot().thaw())
        # Decoded dark/flat images for the open Advanced dialog's checks.
        self._correction_inspections: dict = {}
        self._advanced_settings_editor = (
            advanced_settings_editor
            if advanced_settings_editor is not None
            else self._show_advanced_settings_dialog
        )
        self._performance_diagnostics_dialog: (
            PerformanceDiagnosticsDialog | None
        ) = None
        self._performance_diagnostics_editor = (
            self._show_performance_diagnostics_dialog
        )
        initial = intents.snapshot()
        initial_intent = initial.thaw()
        page_ref = weakref.ref(self)
        self._source_selection = SourceSelectionOwner(
            sources,
            intents,
            lambda wake: ScatteringWorkspace._deliver_observation(
                page_ref, wake
            ),
        )
        self._processed_browser = ProcessedBrowserOwner(
            save_path=initial_intent.save_path,
            project_root=initial_intent.project_root,
            processing_mode=initial_intent.processing_mode,
            deliver=lambda wake: ScatteringWorkspace._deliver_browser_catalog(
                page_ref, wake
            ),
            clock=browse_clock,
        )
        self._deferred_browse_selection: _DeferredBrowseSelection | None = None
        self._deferred_browse_reopen: _DeferredBrowseReopen | None = None
        self._browse_follow_directory = None
        # The latest Browse open a click admitted: All frames applies to its READY adoption alone (ALL-FRAMES-128)
        self._all_frames_open: BrowseLoadRequest | None = None
        # A changed file's reopen after a re-click and the frame labels it returns to (BROWSE-CLICK-128)
        self._recheck_reload: tuple[BrowseLoadRequest, int, tuple[int, ...]] | None = None
        # The latest click's timing under XDART_PERF; a newer click or a failed open drops it unlogged
        self._click_perf: _ClickBrowsePerf | None = None
        self._pending_viewer_2d_path: str | None = None
        self._admission_state: _AdmissionPageOwner | None = None
        self._closing = False
        self._closed = False
        self._deferred_delete_pending = False
        self._deferred_delete_reposted = False
        self._terminal_close: StartClosed | None = None
        self._close_base: StartClosed | None = None
        self._close_identity: RunIdentity | None = None
        self._close_executor: ExecutorClosed | None = None
        self._close_source_pending = False
        self._close_recovery_failures: tuple[RecoveryFailure, ...] = ()
        self._connections: list[
            tuple[Any, Callable[..., object]]
        ] = []

        self._shell_revision = 0
        self._preferences = ScientificPreferences()
        self._native_plot_axis_transition: (
            _NativePlotAxisTransition | None
        ) = None
        self._detector_scope_owner = None
        self._detector_demand_frame = None
        self._last_scientific_projection = None
        self._rendered_image_axis = self._preferences.image_axis
        self._detector_summary_text = "not configured"
        self._poni_detector_name = ""
        self._poni_ready = False
        self._authoring_dependency_availability: tuple[bool, bool] | None = None
        self._project_readiness_key: tuple[str, str] | None = None
        self._project_readiness = SectionHeaderProjection("")
        self._experiment_readiness_key: tuple[bool, str] | None = None
        self._experiment_readiness = SectionHeaderProjection("")
        self._controls_readiness = ControlsReadinessProjection()
        self._artifact_progress: dict[str, ArtifactProgress] = {}
        self._progress = ProgressProjection()
        self._notice_text = ""
        self._launch_notice_identity: RunIdentity | None = None
        self._launch_auto_motor: str | None = None
        self._launch_energy_announced = False

        self._context_projection = ContextProjection()
        self._browse_loader = BrowseLoader()
        self._context_controller = ContextController(
            lifecycle=lifecycle,
            executor=executor,
            browse_loader=self._browse_loader,
            projection=self._context_projection,
        )
        self._workspace_operations = WorkspaceOperationOwner()
        self._authored_assets = AuthoredAssetOwner(intents)
        self._authored_asset_dialog: _AuthoredAssetDialog | None = None
        self._authored_asset_dialog_identity: (
            AuthoredAssetDialogIdentity | None
        ) = None
        self._analysis_slot = OperationSlot()
        self._metadata_operations = MetadataOperationOwner()
        self._background_owner = PresentationBackgroundOwner(capacity_bytes=536_870_912)
        self._background_identity: OperationIdentity | None = None
        self._metadata_dialog = self._scan_roi_dialog = None
        self._metadata_plot_dialog = None
        self._peak_dialog = self._phase_dialog = None
        #: each open fit window's shared fit host (its file-source fits, batches and exports), and the hosts of closed
        #: windows whose worker still drains (NEXT-128-WINDOW-POLISH item 11)
        self._fit_hosts, self._retired_fit_hosts = {}, []
        #: item 14: a frame a fit window stepped Int to, by kind, until Int shows it; a NeXus source's frame labels;
        #: each window's source as last seen (a step within one result keeps its batch)
        self._fit_follow, self._fit_frame_labels, self._fit_seen_sources = {}, {}, {}
        # Live Auto's one question whether its Run expects metadata sidecars (_sync_metadata_question).
        self._metadata_question_dialog = None
        self._metadata_question_shown_for = None
        # When the drain last retried a failed Run's pending cleanup (_settle_failed_cleanup), and since when (with
        # that Run's identity) its retries have failed.
        self._failed_cleanup_retried_at = float("-inf")
        self._failed_cleanup_since: tuple[RunIdentity, tuple[str, str, str, str], float] | None = None
        # A Run's end held while the view draws the frames it fell behind on (_hold_terminal_for_paint): the held
        # events, the frames still undrawn, when the hold began and when a frame was last drawn; and the end released.
        self._terminal_hold: tuple[tuple[StandardRunEvent, ...], int, float, float] | None = None
        self._terminal_released: StandardRunEvent | None = None
        self._scan_roi_generation = 0
        self._peak_generation = self._phase_generation = 0
        self._analysis_identity = None; self._analysis_kind = None
        self._analysis_target = None
        self._analysis_generation = None; self._analysis_anchor = None
        self._analysis_fingerprint = ""; self._analysis_request = None
        self._roi_preview_binding = None
        self._metadata_result = self._scan_roi_result = None
        self._peak_result = self._phase_result = None
        #: each fit window's fit still computing on this page's slot, as admitted: (identity, detached input,
        #: settings), bound to the window when that fit is adopted (RSM-RANGES-FROM-VIEW-1229, review 1 D and E)
        self._fit_admitted = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._shell = ScatteringWorkspaceShell(self)
        layout.addWidget(self._shell)
        from xdart.gui.analysis.workflow_export import WorkflowExportActions
        self._workflow_export_actions = WorkflowExportActions(self, capture=self._capture_workflow_recipe,
            source_root=lambda: self._intents.snapshot().thaw().project_root, status=self._notice)
        self._workflow_export_actions.mount_help_menu(self._shell.browser.menus["Help"])
        self._source_status = SourceStatusView(self._shell.controls)
        self._shell.controls.set_source_widget(
            self._source_status,
            visible=False,
        )

        self._run_timer = QtCore.QTimer(self)
        self._run_timer.setInterval(_LIVE_EVENT_DRAIN_INTERVAL_MS)
        self._browser_catalog_timer = QtCore.QTimer(self)
        self._browser_catalog_timer.setInterval(
            _BROWSER_CATALOG_REFRESH_INTERVAL_MS
        )
        self._deferred_delete_retry_timer = QtCore.QTimer(self)
        self._deferred_delete_retry_timer.setSingleShot(True)
        self._deferred_delete_retry_timer.setInterval(
            _DEFERRED_DELETE_RETRY_INTERVAL_MS
        )
        # This connection must survive _finalize_close long enough to repost
        # the one DeferredDelete event that was held for terminal cleanup.
        self._deferred_delete_retry_timer.timeout.connect(
            self._retry_deferred_delete
        )
        self._connect(
            self._shell.commandRequested, self._handle_shell_command
        )
        self._connect(
            self._source_status.chooseRequested,
            self._choose_source_selection,
        )
        self._observationFinished.connect(
            self._on_observation,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )
        self._connections.append(
            (self._observationFinished, self._on_observation)
        )
        self._browserCatalogFinished.connect(
            self._on_browser_catalog,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )
        self._connections.append(
            (self._browserCatalogFinished, self._on_browser_catalog)
        )
        self._connect(self._run_timer.timeout, self._drain_executor)
        self._connect(
            self._browser_catalog_timer.timeout,
            self._poll_browser_catalog,
        )

        self._refresh_poni_fact(initial)
        self._refresh_shell()
        self._request_observation(initial)
        self._request_browser_catalog()
        self._browser_catalog_timer.start()

    def _operation_context_stamp(
        self, revision: int | None = None
    ) -> OperationContextStamp:
        if revision is None:
            revision = self._intents.snapshot().revision
        selection = self._context_controller.selection
        return OperationContextStamp(
            revision,
            None if selection is None else selection.context_token,
            None if selection is None else selection.display_generation,
        )

    def _experiment_operation_busy(self) -> bool:
        return (self._workspace_operations.busy
                or self._processed_browser.busy
                or self._authored_assets.busy
        )

    def _analysis_operation_busy(self) -> bool:
        return bool(
            self._analysis_slot.owned
            or self._analysis_identity is not None
            or self._metadata_operations.busy
        )

    def _mutating_operation_busy(self) -> bool:
        return (
            self._experiment_operation_busy()
            or self._analysis_operation_busy()
        )

    def _observe_operation_stamp(self, revision: int | None = None) -> None:
        operations = getattr(self, "_workspace_operations", None)
        if operations is not None:
            if revision is None:
                revision = self._intents.snapshot().revision
            operations.observe_stamp(
                ScatteringWorkspace._operation_context_stamp(
                    self, revision
                ),
                intent_revision=revision,
            )

        analysis_slot = getattr(self, "_analysis_slot", None)
        metadata = self._metadata_operations.active
        analysis = (
            metadata.identity
            if metadata is not None
            else getattr(self, "_analysis_identity", None)
        )
        if (
            analysis_slot is not None
            and analysis is not None
            and analysis_slot.current_identity is analysis
        ):
            kind = (
                metadata.request.kind
                if metadata is not None
                else getattr(self, "_analysis_kind", None)
            )
            if kind in {
                "metadata", "metadata_requalification", "scan_plot",
                "roi_preview", "roi_scan",
            }:
                if revision is None:
                    revision = self._intents.snapshot().revision
                stamp = OperationContextStamp(revision)
            else:
                stamp = ScatteringWorkspace._operation_context_stamp(
                    self, revision
                )
            analysis_slot.observe_stamp(stamp)

    def _analysis_generation_for(self, kind: str) -> int:
        if kind in {"metadata", "metadata_requalification"}:
            dialog = self._metadata_operations.dialog_identity("metadata")
            return -1 if dialog is None else dialog.generation
        return (
                self._scan_roi_generation if kind in {"scan_roi", "scan_plot", "roi_preview", "roi_scan"} else
                self._peak_generation if kind == "peak" else self._phase_generation
        )

    def _metadata_plan_for_current(self):
        controller = self._context_controller
        navigation = controller.navigation
        current = navigation.current
        if current is None:
            return None
        from xrd_tools.analysis.scan_operations import MetadataTablePlan
        processing_mode = self._intents.snapshot().thaw().processing_mode
        source = current.artifact
        metadata_format = None
        if (
            tool_from_mode_text(processing_mode) is Tool.IMAGE_VIEWER
            and current.source_scan == "viewer-2d"
            and current.artifact == "viewer-2d"
        ):
            context = controller.viewer_2d_context
            selection = controller.selection
            frame = controller.viewer_2d_frame
            original_path = getattr(context, "original_path", None)
            canonical_path = (
                os.path.abspath(os.path.expanduser(original_path))
                if type(original_path) is str and original_path
                else None
            )
            if not (
                controller.viewer_2d_owned
                and context is controller._runtime._viewer_2d
                and selection is not None
                and selection.kind is ContextKind.VIEWER_2D
                and selection.names(context)
                and navigation.current is current
                and controller.owns_frame(current)
                and frame is not None
                and getattr(frame, "label", None)
                == current.local_frame_label
                and canonical_path == original_path
            ):
                return None
            # any file the 2D Viewer shows, not only a TIFF: the headless selection reads an Eiger master, a NeXus stack
            # or a processed NeXus and refuses others in words; the Metadata and ROI Statistics windows both follow
            # (NEXT-1219-ROI-BROWSED-SOURCE; his pick "Both windows follow")
            source = original_path
            metadata_format = "auto"
        return MetadataTablePlan(
            source,
            metadata_format=metadata_format,
        )

    def _current_analysis_request(self, kind, target):
        from .analysis_mount import (analysis_request_facts,
            metadata_plan_from_syntax, phase_wavelength_angstrom, scan_plot_plan)
        try:
            if kind in {"metadata", "metadata_requalification"}:
                if target == "metadata":
                    plan = self._metadata_plan_for_current()
                else:
                    dialog = self._scan_roi_dialog
                    if dialog is None: return None
                    plan = metadata_plan_from_syntax(
                        dialog.source_widget.external_source_syntax())
                return None if plan is None else analysis_request_facts(plan)
            dialog = self._scan_roi_dialog
            if kind == "scan_plot" and dialog is not None:
                x, y, norm, right, log, table, roi = dialog.vnext_plot_values()
                if table is None: return None
                return analysis_request_facts(scan_plot_plan(x, y, norm),
                    table=table, roi=roi, render=(right, log))
            if kind in {"roi_preview", "roi_scan"} and dialog is not None:
                table = dialog._vnext_table_result
                if table is None: return None
                if kind == "roi_preview":
                    if not table.labels: return None
                    from xrd_tools.analysis.scan_operations import RoiPreviewPlan
                    label = dialog._roi_preview_label
                    if label not in table.labels: return None
                    return analysis_request_facts(RoiPreviewPlan.from_table(
                        table, label=label))
                picker = dialog._roi_dialog
                binding = self._roi_preview_binding
                if (picker is None or binding is None or binding[0] is not table
                        or binding[-1] is not picker): return None
                from xrd_tools.analysis.scan_operations import RoiScanPlan
                plan = RoiScanPlan.from_table(table,
                    signals=tuple(picker.roi_signals()),
                    mask_saturation=picker.mask_saturated())
                return analysis_request_facts(
                    plan, picker=(*binding[1:-1], id(picker)))
            if kind in {"peak", "phase"}:
                dialog = self._peak_dialog if kind == "peak" else self._phase_dialog
                trace, anchor = self._capture_analysis_trace(kind)
                if dialog is None or trace is None or anchor is None: return None
                values = dialog.vnext_fit_values()
                if kind == "peak":
                    from xrd_tools.analysis import DisplayedPeakFitPlan
                    plan = DisplayedPeakFitPlan(trace, **values)
                else:
                    from xrd_tools.analysis import DisplayedPhaseFitPlan
                    wavelength = phase_wavelength_angstrom(
                        self._context_controller, anchor.frame)
                    plan = DisplayedPhaseFitPlan(
                        trace, wavelength_angstrom=wavelength, **values)
                return analysis_request_facts(plan)
        except (AttributeError, TypeError, ValueError):
            return None
        return None

    def _metadata_dialog_for(
        self, identity: object,
    ) -> object | None:
        if (
            type(identity) is not MetadataDialogIdentity
            or self._metadata_operations.dialog_identity(identity.target)
            is not identity
        ):
            return None
        return getattr(self, f"_{identity.target}_dialog", None)

    def _set_metadata_dialog_status(
        self, identity: object, message: object,
    ) -> None:
        dialog = self._metadata_dialog_for(identity)
        show = getattr(dialog, "show_status", None)
        status = None if dialog is None else getattr(dialog, "status", None)
        if callable(show):  # the ROI Statistics window reads a refusal as words (NEXT-1217-EIGER-SOURCES)
            show(message)
        elif status is not None:
            status.setText(str(message or ""))

    def _finish_metadata_refresh(
        self, identity: object, message=None,
    ) -> WorkspaceRefreshEffect:
        if message is not None:
            self._set_metadata_dialog_status(identity, message)
        # Metadata never locks editable fields or repaints science.  Its final
        # transition does, however, release the mutually-exclusive Run and
        # mutating-action affordances through one controls-only projection.
        # A newer deferred request owns that handoff and either starts with its
        # own projection or is dropped with a controls effect by dispatch.
        return (
            WorkspaceRefreshEffect.DIALOG
            if (
                self._analysis_operation_busy()
                or self._metadata_operations.deferred is not None
            )
            else WorkspaceRefreshEffect.CONTROLS
        )

    def _begin_analysis(self, kind, plan, generation, *, target=None,
                        request=None, anchor=None, table=None, roi=None):
        if (
            kind in {"metadata", "metadata_requalification"}
            or self._authored_assets.busy
            or self._analysis_identity is not None
        ):
            return None
        from .analysis_mount import (analysis_request_facts,
            analysis_start_allowed, display_anchor_matches)
        target = kind if target is None else target
        request = analysis_request_facts(plan) if request is None else request
        if (not analysis_start_allowed(self)
                or request != self._current_analysis_request(kind, target)):
            return None
        fit = kind in {"peak", "phase"}; fingerprint = (
            plan.trace.trace_fingerprint if fit else "")
        if fit and not display_anchor_matches(
                self, anchor, fingerprint, generation): return None
        stamp = (self._operation_context_stamp() if fit else
                 OperationContextStamp(self._intents.snapshot().revision))
        names = {"roi_preview": "begin_roi_preview",
                 "roi_scan": "begin_roi_scan", "peak": "begin_peak_fit",
                 "phase": "begin_phase_fit"}
        identity = (self._analysis_slot.begin_scan_plot(plan, table, roi, stamp)
                    if kind == "scan_plot" else
                    getattr(self._analysis_slot, names[kind])(plan, stamp))
        if identity is None: return None
        self._analysis_kind, self._analysis_generation = kind, generation
        self._analysis_target, self._analysis_identity = target, identity
        self._analysis_anchor, self._analysis_fingerprint = anchor, fingerprint
        self._analysis_request = request
        if fit:
            self._sync_fit_frames(kind)
        self._ensure_timer()
        if target == "scan_roi" and self._scan_roi_dialog is not None:
            self._scan_roi_dialog.set_analysis_busy(kind)
        message = f"Running {kind.replace('_', ' ')}…"
        self._notice(message)
        if target == "scan_roi" and self._scan_roi_dialog is not None:
            self._scan_roi_dialog.status.setText(message)
        self._refresh_shell(
            preserve_display=True,
            preserve_scientific=True,
        )
        return identity

    def _metadata_context_stamp(self) -> OperationContextStamp:
        return OperationContextStamp(self._intents.snapshot().revision)

    def _classify_metadata_request(
        self, captured: MetadataRequest,
    ) -> MetadataDisposition:
        controller = self._context_controller
        kind = captured.kind
        from .analysis_mount import analysis_start_allowed
        return self._metadata_operations.classify(
            captured,
            current_request=self._current_analysis_request(
                kind, captured.target,
            ),
            blocked=bool(
                self._analysis_slot.owned
                or self._analysis_identity is not None
                or self._authored_assets.busy
                or controller.browse_pending
                or controller.viewer_1d_cleanup_pending
                or controller.viewer_2d_cleanup_pending
            ),
            start_allowed=analysis_start_allowed(self),
            closing=self._closing or self._closed,
        )

    def _start_metadata_request(
        self, captured: MetadataRequest,
    ) -> OperationIdentity | None:
        if self._classify_metadata_request(captured) is not MetadataDisposition.READY:
            return None
        method = (
            self._analysis_slot.begin_metadata_requalification
            if captured.kind == "metadata_requalification"
            else self._analysis_slot.begin_metadata
        )
        context = self._metadata_context_stamp()
        identity = method(captured.plan, context)
        if identity is None:
            return None
        process = self._metadata_operations.start(
            captured, identity, context,
        )
        if process is None:
            self._analysis_slot.cancel(identity)
            return None
        self._ensure_timer()
        message = f"Running {captured.kind.replace('_', ' ')}…"
        self._notice(message)
        self._set_metadata_dialog_status(captured.dialog, message)
        self._refresh_shell(
            preserve_display=True,
            preserve_scientific=True,
        )
        return identity

    def _submit_metadata(
        self, plan, *, target="metadata", request=None, candidate=None,
    ):
        from .analysis_mount import analysis_request_facts
        request = analysis_request_facts(plan) if request is None else request
        if candidate is not None:
            from xrd_tools.analysis.scan_operations import (
                MetadataTableRequalificationPlan,
            )
            plan = MetadataTableRequalificationPlan(
                candidate.receipt, candidate.table_fingerprint,
            )
        dialog = self._metadata_operations.dialog_identity(target)
        captured = self._metadata_operations.capture(
            plan,
            request,
            target=target,
            dialog=dialog,
            candidate=candidate,
        )
        if captured is None:
            return None
        # Install the newest exact request before classifying it.  A transient
        # Browse/viewer cleanup or analysis-slot race must not make the first
        # click disappear, and a newer cross-target request always supersedes
        # an older one.
        disposition = self._classify_metadata_request(captured)
        if disposition is MetadataDisposition.TRANSIENT:
            self._notice("Metadata queued…")
            self._ensure_timer()
            return None
        if disposition is not MetadataDisposition.READY:
            self._metadata_operations.drop(captured)
            self._explain_metadata_held(captured.dialog)
            return None
        identity = self._start_metadata_request(captured)
        if identity is not None:
            return identity
        # begin_* owns the final CAS.  If another owner won between the
        # readiness check and that CAS, retain the exact request only for a
        # recognized transient blocker.
        if (
            self._classify_metadata_request(captured)
            is not MetadataDisposition.TRANSIENT
        ):
            self._metadata_operations.drop(captured)
            self._explain_metadata_held(captured.dialog)
        else:
            self._notice("Metadata queued…")
            self._ensure_timer()
        return None

    #: A Run in these phases keeps the metadata table unread: it is read from the Run's own output.
    _METADATA_HELD_PHASES = frozenset({
        RunPhase.PREPARING, RunPhase.STARTING, RunPhase.RUNNING, RunPhase.PAUSING, RunPhase.PAUSED,
        RunPhase.RESUMING, RunPhase.STOPPING, RunPhase.FINALIZING,
    })
    _METADATA_HELD = "Metadata is available after the Run stops; then press Metadata again."

    def _metadata_held_by_run(self) -> bool:
        return self._lifecycle.phase in self._METADATA_HELD_PHASES

    def _explain_metadata_held(self, identity: object) -> None:
        """A request a Run holds shows the frames the Run holds in memory (``_metadata_from_run``); with none, it leaves
        the window empty and says why (maintainer, 2026-10-25: "i also got this blank meta data when i paused a live
        run ... say why it's empty for now, but i want to revisit this")."""
        if self._metadata_held_by_run() and not self._metadata_from_run(identity):
            self._set_metadata_dialog_status(identity, self._METADATA_HELD)

    def _metadata_from_run(self, identity: object) -> bool:
        """RUN-METADATA-IN-MEMORY: while a Run holds its output, paused or running, the Metadata window shows the
        current scan's frames the Run holds in memory, from their published frame records. It never opens the file the
        Run writes: on Windows an open reader can make the Run's next save fail at Resume. The table is not kept as the
        page's metadata result, which reopening requalifies against its source and the ROI window adopts; this one has
        no source. False when the window is not open or the Run holds no frame of the current scan yet."""
        dialog = self._metadata_dialog_for(identity)
        controller = self._context_controller
        current = controller.navigation.current
        context = controller.acquisition_context
        display = None if context is None else getattr(context, "publication_store", None)
        reader = getattr(display, "resident_frame_metadata", None)
        if (dialog is None or identity.target != "metadata" or current is None or not callable(reader)
                or current.run_identity is not controller.run_identity):
            return False
        frames = reader(current.artifact)
        if not frames:
            return False
        from xrd_tools.analysis.scan_operations import AnalysisDisposition, metadata_table_from_frames
        table = metadata_table_from_frames(frames)
        if table.disposition is not AnalysisDisposition.COMPLETED:
            dialog.clear_result()
            dialog.status.setText(f"{self._METADATA_HELD} ({table.code})")
            return True
        dialog.adopt_result(table)
        known = {key.local_frame_label for key in display.catalog_snapshot().entries
                 if key.artifact == current.artifact}
        shown, others = len(table.labels), len(known - set(table.labels))
        frames_text = f"{shown} frame{'' if shown == 1 else 's'}"
        dialog.status.setText(
            f"Read from the Run's memory: {frames_text} so far. Press Metadata again to add later frames."
            if not others else
            f"Read from the Run's memory: {frames_text} so far. After the Run stops, press Metadata again to see "
            f"{others} other listed frame{'' if others == 1 else 's'}.")
        return True

    def _dispatch_deferred_metadata(self) -> WorkspaceRefreshEffect:
        captured = self._metadata_operations.deferred
        if captured is None:
            return WorkspaceRefreshEffect.NONE
        disposition = self._classify_metadata_request(captured)
        if disposition is MetadataDisposition.TRANSIENT:
            return WorkspaceRefreshEffect.NONE
        held = self._METADATA_HELD if self._metadata_held_by_run() else "Metadata request is no longer current."
        if disposition is not MetadataDisposition.READY:
            self._metadata_operations.drop(captured)
            return self._finish_metadata_refresh(captured.dialog, held)
        identity = self._start_metadata_request(captured)
        if identity is not None:
            return WorkspaceRefreshEffect.DIALOG
        if (
            self._classify_metadata_request(captured)
            is not MetadataDisposition.TRANSIENT
        ):
            self._metadata_operations.drop(captured)
            return self._finish_metadata_refresh(captured.dialog, held)
        self._ensure_timer()
        return WorkspaceRefreshEffect.NONE

    def _capture_analysis_trace(self, kind):
        from .analysis_mount import capture_display_anchor, displayed_trace_input
        current = self._context_controller.navigation.current
        projection = self._last_scientific_projection
        if current is None or projection is None: return None, None
        if projection.background_set:  # the curve as shown: the view subtracts a 1-D background as it draws
            from .context_projection import followed_traces
            projection = replace(projection, traces=followed_traces(
                projection.traces, getattr(self._background_owner, "follow_trace", None)))
        try: trace = displayed_trace_input(projection, current)
        except (TypeError, ValueError): return None, None
        generation = self._analysis_generation_for(kind)
        anchor = capture_display_anchor(self, trace.trace_fingerprint, generation)
        return (trace, anchor) if anchor is not None else (None, None)

    def _analysis_dialog_closed(self, target, dialog):
        field = f"_{target}_dialog"
        if getattr(self, field, None) is not dialog: return
        setattr(self, field, None)
        host = self._fit_hosts.pop(target, None) if target in {"peak", "phase"} else None
        if host is not None:  # its fit is dropped; its worker drains before the page closes
            host.retire()
            self._retired_fit_hosts.append(host)
        if target in {"metadata", "scan_roi"}:
            from .analysis_mount import cancel_owned
            token = self._metadata_operations.dialog_identity(target)
            cancel_owned(
                self._analysis_slot,
                self._metadata_operations.close_dialog(token),
            )
        if target != "metadata":
            generation = f"_{target}_generation"
            setattr(self, generation, getattr(self, generation) + 1)
        if self._analysis_target == target:
            from .analysis_mount import cancel_owned
            cancel_owned(self._analysis_slot, self._analysis_identity)
        if target == "scan_roi":
            self._roi_preview_binding = self._scan_roi_result = None
        elif target == "peak": self._peak_result = None
        elif target == "phase":
            self._phase_result = None
            # The list stays the view's plot options (PHASE-ANALYSIS-128): the window's binding leaves the current
            # view before the window is deleted. Nothing a CIF still being read returns reaches this window; the view
            # keeps its Add CIF… worker until it stops, and the page's close waits for it through the view's.
            self._shell.scientific.detach_phase_list(dialog.phase_binding)
            dialog.phase_source.shutdown()
            self._shell.scientific.retire_phase_worker(dialog.phase_source.add_worker)

    def _open_analysis_mount(self, target, *, focus_roi=False):
        field = f"_{target}_dialog"; dialog = getattr(self, field)
        created = dialog is None
        if created:
            if target == "metadata":
                from .analysis_mount import MetadataResultDialog, open_metadata_plot
                dialog = MetadataResultDialog(self)
                dialog.plotRequested.connect(lambda source: open_metadata_plot(self, source))
            elif target == "scan_roi":
                from xdart.gui.analysis.scan_plot_dialog import ScanPlotDialog
                dialog = ScanPlotDialog(parent=self, vnext_submit=self._scan_analysis_action)
            elif target == "peak":
                from xdart.gui.analysis.peak_fit_dialog import PeakFitDialog
                dialog = PeakFitDialog(parent=self, vnext_submit=lambda action, values: self._fit_window_action(
                    "peak", action, values), source=True)
                dialog.busy_probe = lambda: self._fit_busy("peak")
            else:
                from xdart.gui.analysis.phase_fit_dialog import PhaseFitDialog
                dialog = PhaseFitDialog(parent=self, vnext_submit=lambda action, values: self._fit_window_action(
                    "phase", action, values), source=True)
                dialog.busy_probe = lambda: self._fit_busy("phase")
                # its list is this view's reference phases, attached before it opens (PHASE-ANALYSIS-128)
                self._shell.scientific.attach_phase_list(dialog.phase_binding)
            dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
            setattr(self, field, dialog)
            if target in {"peak", "phase"}:
                dialog._export_snapshot_provider = lambda t=target: self._fit_export_snapshot(t)
                dialog.background_template_row.describe_displayed = lambda t=target: self._displayed_template(t)
                self._mount_fit_host(target, dialog)
            if target in {"metadata", "scan_roi"}:
                if self._metadata_operations.open_dialog(target) is None:
                    dialog.close()
                    setattr(self, field, None)
                    return
            dialog.finished.connect(lambda _value, t=target, d=dialog:
                                    self._analysis_dialog_closed(t, d))
        dialog.show(); dialog.raise_(); dialog.activateWindow()
        if target in {"peak", "phase"} and dialog.fit_source() is None:
            self._refresh_fit_trace(target)
        elif target == "metadata":
            from .analysis_mount import analysis_result_matches
            current_request = self._current_analysis_request(
                "metadata", "metadata"
            )
            retained = self._metadata_result
            if (
                retained is not None
                and analysis_result_matches(retained, current_request)
            ):
                dialog.clear_result()
                self._submit_metadata(
                    None, target="metadata",
                    request=current_request, candidate=retained,
                )
            else:
                self._metadata_result = None
                dialog.clear_result()
                self._metadata_from_current()
        elif target == "scan_roi":
            # a new window opens on the Data Browser's scan; a file picked in it later stays (maintainer, 2026-11-20:
            # "Fold into 1.2.17", "On open only (Recommended)"; NEXT-1217-EIGER-SOURCES)
            browsed = self._metadata_plan_for_current() if created and not self._metadata_held_by_run() else None
            if browsed is not None and type(browsed.source) is str and browsed.source:
                dialog.load_uri(browsed.source)
            else:
                browsed = None
                if created and self._metadata_result is not None:
                    dialog.set_vnext_metadata(self._metadata_result)
            if focus_roi and browsed is None and dialog._vnext_table_result is None:
                dialog.status.setText("Choose a source, then Plot ROI.")

    def _metadata_from_current(self):
        plan = self._metadata_plan_for_current()
        if plan is None:
            if self._metadata_held_by_run():  # before a Run's first frame too (Codex N-acb7b192 B-R1)
                self._explain_metadata_held(self._metadata_operations.dialog_identity("metadata"))
                return
            self._notice("Select a retained frame first."); return
        from .analysis_mount import analysis_request_facts
        request = analysis_request_facts(plan)
        self._submit_metadata(
            plan,
            request=request,
        )

    def _scan_analysis_action(self, action, value):
        if action == "close":
            self._analysis_dialog_closed("scan_roi", self._scan_roi_dialog); return
        if action == "roi_cancel":
            from .analysis_mount import cancel_owned
            if self._analysis_kind == "roi_scan":
                cancel_owned(self._analysis_slot, self._analysis_identity)
                self._scan_roi_dialog.status.setText("Cancelling ROI computation; waiting for cleanup…")
            return
        if action == "metadata":
            from .analysis_mount import cancel_owned
            self._scan_roi_generation += 1
            self._roi_preview_binding = self._scan_roi_result = None
            if self._analysis_target == "scan_roi": cancel_owned(self._analysis_slot, self._analysis_identity)
            if self._scan_roi_dialog is not None: self._scan_roi_dialog.clear_vnext_metadata()
            from .analysis_mount import analysis_request_facts, metadata_plan_from_syntax
            plan = metadata_plan_from_syntax(value)
            if plan is not None:
                self._submit_metadata(
                    plan, target="scan_roi",
                    request=analysis_request_facts(plan),
                )
            return
        if action == "scan_plot" and value:
            from .analysis_mount import analysis_request_facts, scan_plot_plan
            x, y, norm, right, log, table, roi = value
            plan = scan_plot_plan(x, y, norm)
            request = analysis_request_facts(
                plan, table=table, roi=roi, render=(right, log))
            self._begin_analysis("scan_plot", plan, self._scan_roi_generation,
                target="scan_roi", request=request, table=table, roi=roi); return
        if action == "roi_preview" and value is not None and value.labels:
            dialog = self._scan_roi_dialog
            if dialog is None or value is not dialog._vnext_table_result: return
            dialog._roi_preview_label = value.labels[0]
            dialog._roi_preview_waiting = True
            self._dispatch_roi_preview()

    def _request_roi_preview_frame(self, table, picker, label):
        dialog = self._scan_roi_dialog
        if (dialog is None or dialog._vnext_table_result is not table
                or dialog._roi_dialog is not picker or label not in table.labels): return
        if self._analysis_identity is not None and self._analysis_kind not in {"roi_preview", "scan_plot"}:
            picker.set_preview_pending(message="ROI computation is running; wait before selecting another frame.")
            return
        dialog._roi_preview_label = label
        dialog._roi_preview_waiting = True
        picker.set_preview_pending(label)
        if self._analysis_identity is not None and self._analysis_kind == "roi_preview":
            from .analysis_mount import cancel_owned
            cancel_owned(self._analysis_slot, self._analysis_identity)
        self._dispatch_roi_preview()
        self._ensure_timer()

    def _dispatch_roi_preview(self):
        dialog = self._scan_roi_dialog
        if (dialog is None or not dialog._roi_preview_waiting
                or self._closing or self._closed or self._analysis_identity is not None): return
        table, label = dialog._vnext_table_result, dialog._roi_preview_label
        if table is None or label not in table.labels: return
        picker, binding = dialog._roi_dialog, self._roi_preview_binding
        if (picker is not None and binding is not None and binding[0] is table
                and binding[-1] is picker and binding[4] == label):
            dialog._roi_preview_waiting = False
            picker.set_preview_pending()
            return
        from .analysis_mount import analysis_request_facts
        from xrd_tools.analysis.scan_operations import RoiPreviewPlan
        plan = RoiPreviewPlan.from_table(table, label=label)
        self._begin_analysis("roi_preview", plan, self._scan_roi_generation,
            target="scan_roi", request=analysis_request_facts(plan))

    def _refresh_fit_trace(self, kind):
        trace, anchor = self._capture_analysis_trace(kind)
        dialog = self._peak_dialog if kind == "peak" else self._phase_dialog
        if trace is None or dialog is None:
            self._notice("Select one displayed 1-D trace first."); return None
        from .analysis_mount import phase_wavelength_angstrom
        options = ({'wavelength': phase_wavelength_angstrom(self._context_controller, anchor.frame)}
                   if kind == 'phase' and anchor is not None else {})
        dialog.set_vnext_trace(trace, **options); return trace

    def _fit_export_snapshot(self, kind):
        """Detach the current displayed trace and controls, never an earlier fit's input (a file source: the frame
        its window shows)."""
        dialog = self._peak_dialog if kind == "peak" else self._phase_dialog
        host = self._fit_hosts.get(kind)
        if dialog is not None and host is not None and dialog.fit_source() is not None:
            return host.snapshot
        trace, anchor = self._capture_analysis_trace(kind)
        if trace is None or anchor is None or dialog is None:
            return None
        from .analysis_mount import phase_wavelength_angstrom
        from xdart.gui.analysis.fit_export import snapshot_from_trace, plain_settings
        return snapshot_from_trace(trace,
            wavelength=phase_wavelength_angstrom(self._context_controller, anchor.frame),
            settings=plain_settings(dialog.vnext_fit_values()))

    def _displayed_template(self, kind):
        """The file, frame and 1-D mode behind the displayed trace, as ``(path, frame, mode)``, or None: a chosen
        template file that is this one starts at its frame and mode (NEXT-128-PEAK-FIT)."""
        trace, anchor = self._capture_analysis_trace(kind)
        if trace is None:
            return None
        from .analysis_mount import displayed_template_candidate
        candidate, _reason = displayed_template_candidate(self._context_controller, trace,
                                                          None if anchor is None else anchor.frame)
        return None if candidate is None else (candidate.path, candidate.frame, candidate.mode)

    def _capture_template(self, kind):
        """Use displayed (NEXT-128-PEAK-FIT; PHASE-ANALYSIS-128 for the substrate): the fit's own displayed input,
        and the file, frame and mode behind it, which the first fit checks."""
        dialog = self._peak_dialog if kind == "peak" else self._phase_dialog
        if dialog is None:
            return
        trace, anchor = self._capture_analysis_trace(kind)
        if trace is None:
            dialog.status.setText("Select one displayed 1-D trace first: it becomes the template.")
            return
        from .analysis_mount import displayed_template_candidate
        candidate, reason = displayed_template_candidate(self._context_controller, trace,
                                                         None if anchor is None else anchor.frame)
        dialog.capture_background_template(trace, candidate, reason)

    # ---- the fit windows' Source and Batch (NEXT-128-WINDOW-POLISH item 11) ------------------------------------
    # The maintainer, 2026-11-03: "an option to choose a separate source than the nexus file selected in the main
    # window in the fit windows"; his "Yes, in 1.2.8 with Batch" and "Stored rows; fit the substrate". With Int's
    # display as the source, Fit and Reload stay on this page's analysis slot; a file source's Reload, Fit and export,
    # and every Batch (each frame's stored 1-D curve), run on the window's shared fit host.
    _FIT_WAITS = "A fit, batch or Run is running; try again when it is done."

    def _fit_dialog(self, kind):
        return self._peak_dialog if kind == "peak" else self._phase_dialog

    def _fit_busy(self, kind):
        host = self._fit_hosts.get(kind)
        return ((self._analysis_target == kind and self._analysis_identity is not None)
                or (host is not None and host.computing))

    def _mount_fit_host(self, kind, dialog):
        from xdart.gui.analysis.snapshot_fit_host import SnapshotFitHost
        from xdart.gui.pages.values import PageCleanup
        # a closed window's host is kept only while its worker drains
        self._retired_fit_hosts = [retired for retired in self._retired_fit_hosts
                                   if retired.shutdown().status is not PageCleanup.CLEAN]
        # a Fit all is tied to the window and its own source, not to the result Int shows (the scope's third part):
        # it finishes on its file and keeps its rows when Int moves on (item 14, the maintainer's "Yes fix it now")
        host = SnapshotFitHost(kind, parent=self, current=lambda: self._fit_file_target(kind),
                               scope=lambda: self._fit_scope(kind), batch=lambda: self._fit_batch_targets(kind),
                               dialog=dialog, owns_phase_source=False, pin=lambda scope: scope[:2])
        self._fit_hosts[kind] = host
        dialog.frame_number = lambda trace: self._fit_frame_number(kind, trace)  # titles number frames as Int does
        dialog.batch_btn.clicked.connect(lambda _checked=False: self._fit_batch(kind))
        dialog.source_row.changed.connect(lambda: self._fit_source_changed(kind))
        dialog.source_row.frameChosen.connect(lambda frame: self._fit_frame_chosen(kind, frame))
        dialog.source_row.describe_displayed = lambda: self._displayed_template(kind)
        dialog.export_actions.export = lambda path: self._fit_export(kind, path)
        self._fit_seen_sources[kind] = dialog.fit_source()
        self._sync_fit_batch(kind)
        self._sync_fit_frames(kind)

    def _fit_window_action(self, kind, action, values):
        """Int's fit windows' actions: Int's display source to this page's slot, a file source to the window's host."""
        dialog, host = self._fit_dialog(kind), self._fit_hosts.get(kind)
        handler = self._peak_analysis_action if kind == "peak" else self._phase_analysis_action
        if action == "close" or dialog is None or host is None:
            return handler(action, values)
        if dialog.fit_source() is None:
            if action in {"fit", "reload", "capture_template"} and host.computing:
                dialog.status.setText(self._FIT_WAITS)
                return None
            if action == "reload":
                host.invalidate()  # explicit Reload releases the held batch, just as the file-source route does
                dialog.set_batch_running(False)
            if action == "fit":
                if host.batch_scope_changed():  # rows of a result Int no longer shows: Fit current follows Int
                    host.invalidate()
                    dialog.set_batch_running(False)
                self._refresh_fit_trace(kind)  # the window shows the trace it fits: the one Int shows now
                # its settings derived again on that trace (RSM-FIT-WINDOWS-UI-1229 B1): Full's range is this
                # trace's finite extent, not the one shown when Fit was clicked
                values = dialog.vnext_fit_values()
            return handler(action, values)
        if action == "capture_template":
            return self._capture_source_template(kind)
        from .analysis_mount import analysis_start_allowed
        if action in {"fit", "reload"} and not analysis_start_allowed(self, except_host=host):
            dialog.status.setText(self._FIT_WAITS)
            return None
        return host._action(action, values)

    def _fit_batch(self, kind):
        """Fit all (or Stop): every frame of the source's NeXus result, on the window's host."""
        dialog, host = self._fit_dialog(kind), self._fit_hosts.get(kind)
        if dialog is None or host is None:
            return
        from .analysis_mount import analysis_start_allowed
        if not host._batching and not analysis_start_allowed(self, except_host=host):
            dialog.status.setText(self._FIT_WAITS)
            return
        host._batch()

    def _fit_batch_source(self, kind):
        """The batch's NeXus result as ``(path, mode, entry, unit)`` and "", or None and why there is none: a file
        source's own, or the file and 1-D mode behind Int's displayed trace on its displayed unit."""
        dialog = self._fit_dialog(kind)
        source = None if dialog is None else dialog.fit_source()
        if source is not None:
            if source.kind != "nexus":
                return None, ("An .xye file holds one curve, so it has no frames to batch: choose a processed NeXus "
                              "result in the Source card.")
            return (source.path, source.mode, source.entry, None), ""
        trace, anchor = self._capture_analysis_trace(kind)
        if trace is None:
            return None, ("Fit all fits the frames of a processed NeXus result: show one in Int (open it in Browse), "
                          "or choose its file in the Source card.")
        from .analysis_mount import displayed_template_candidate
        candidate, why = displayed_template_candidate(self._context_controller, trace,
                                                      None if anchor is None else anchor.frame)
        if candidate is None:
            return None, f"Fit all fits the frames of a processed NeXus result: {why}."
        return (candidate.path, candidate.mode, candidate.entry, trace.axis_unit or None), ""

    def _sync_fit_batch(self, kind):
        """Batch's state for the window's source (re-evaluated as Int's display changes): enabled with a NeXus result
        to batch, its tooltip naming what it fits; otherwise disabled, saying why."""
        dialog = self._fit_dialog(kind)
        if dialog is None or kind not in self._fit_hosts:
            return
        facts, reason = self._fit_batch_source(kind)
        if facts is None:
            dialog.set_batch_reason(reason)
            return
        if dialog.fit_source() is None and self._fit_hosts[kind].batch_scope_changed():
            # Int shows another file, mode or unit: the held rows stay, tied to their file, until Fit current, Reload or
            # Fit all follows Int (item 14, the maintainer's "Yes fix it now"; R8 dropped them here)
            self._fit_hosts[kind].note_other_result()
        path, mode, _entry, _unit = facts
        substrate = "template" if kind == "peak" else "substrate"
        shown = ("" if dialog.fit_source() is not None else
                 ": Int's χ slice, normalization and Set BG are display-only and are not applied")
        dialog.set_batch_reason("", f"Fit every frame of {Path(path).name} ({mode}) with these settings, from each "
                                    f"frame's stored 1-D curve as saved{shown}; remove a {substrate} with the "
                                    f"{substrate.capitalize()} background. The trend plots the results against the "
                                    "frame number.")

    def _sync_fit_batches(self):
        """After a render: each open window following Int's display re-evaluates its Batch and mirrors Int's frames
        (never failing a render; a page double without fit windows has none, as ``analysis_start_allowed`` reads
        it)."""
        for kind in tuple(getattr(self, "_fit_hosts", None) or ()):
            dialog = self._fit_dialog(kind)
            if dialog is None or not dialog.isVisible() or dialog.fit_source() is not None:
                continue
            try:
                self._sync_fit_batch(kind)
                self._sync_fit_frames(kind)
            except Exception:  # noqa: BLE001 - a Batch tooltip or a frame list never breaks Int's render
                _LOG.exception("Fit window Batch or frames state failed")

    def _sync_fit_frames(self, kind):
        """The Source card's Frame row (item 14): Int's frames, mirrored from its footer, while the window follows
        Int's display, and a frame the window stepped Int to followed once Int shows it; a NeXus source's own frame
        selected. Cheap after a render: Int's prefix rule adds only the frames Int gained."""
        dialog = self._fit_dialog(kind)
        row = None if dialog is None else getattr(dialog, "source_row", None)
        if row is None:
            return
        row.set_busy("A fit is running; step frames when it is done." if self._fit_busy(kind) else "")
        source = dialog.fit_source()
        if source is not None:
            if source.kind == "nexus":
                row.select_frame(source.frame)
            return
        footer = self._shell.scientific.frame_selector
        row.mirror_frames(footer)
        follow = getattr(self, "_fit_follow", None)
        wanted = None if follow is None else follow.get(kind)
        if wanted is None:
            return
        if self._context_controller.navigation.current is not wanted:
            if footer.currentData() is not wanted:
                follow.pop(kind, None)  # Int was moved elsewhere: nothing more to follow
            return
        trace, _anchor = self._capture_analysis_trace(kind)
        if trace is not None:  # Int shows the stepped frame's trace: this window shows it too
            follow.pop(kind, None)
            host = self._fit_hosts.get(kind)
            if host is not None:
                if host.batch_scope_changed():  # rows of a result Int no longer shows: a step follows Int
                    host.invalidate()
                else:
                    host.forget_shown()  # keep the batch, but its old frame's fit cannot be redrawn over this trace
                dialog.set_batch_running(False)  # the valid new trace can be fitted after clear_input held Fit
            self._refresh_fit_trace(kind)

    def _fit_frame_chosen(self, kind, frame):
        """A step or pick in the Source card's Frame row (item 14; the maintainer's "Mirror Int's frames"): a NeXus
        source's frame, read on the window's host while Int stays put; following Int's display, Int's own frame
        selector moves (its footer's path) and the window shows that frame's trace once Int does."""
        dialog, host = self._fit_dialog(kind), self._fit_hosts.get(kind)
        if dialog is None or host is None:
            return
        if self._fit_busy(kind):
            dialog.status.setText(self._FIT_WAITS)
            self._sync_fit_frames(kind)  # back to the frame shown
            return
        source = dialog.fit_source()
        if source is not None:
            if source.kind == "nexus":
                dialog.source_row.step_frame(frame)
            return
        footer = self._shell.scientific.frame_selector
        index = next((position for position, item in enumerate(footer.exact_frames) if item is frame), -1)
        if index < 0:
            self._sync_fit_frames(kind)
            return
        self._fit_follow[kind] = frame
        footer.setCurrentIndex(index)

    def _fit_source_labels(self, source):
        """A NeXus source's frame labels for its Frame row (``_fit_labels``)."""
        return self._fit_labels(source.path, source.mode, source.entry)

    def _fit_labels(self, path, mode, entry):
        """A NeXus result's frame labels in a 1-D mode, read once per file, mode and entry (a few ms); none when the
        file cannot be read now (the source row says why)."""
        from xrd_tools.analysis.fit_sources import IntResultRows
        key = (str(path), mode, entry)
        cached = self._fit_frame_labels.get(key)
        if cached is None:
            try:
                cached = tuple(IntResultRows(path, mode=mode, entry=entry).labels())
            except (OSError, ValueError, KeyError):
                cached = ()
            self._fit_frame_labels = {key: cached}  # one file's labels kept
        return cached

    def _fit_frame_number(self, kind, trace):
        """A fit window's trace's frame as Int's footer numbers it (item 14: "Fit Should also start from 1 like Int"),
        or None: Int's own caption for the frame it shows, else the frame's place among its result's frames, from 1."""
        receipt = trace.receipt
        label = str(receipt.frame_label)
        if "=" not in label:  # Int's display: the caption Int's footer gives the frame it shows
            current = self._context_controller.navigation.current
            if current is None or str(getattr(current, "local_frame_label", "")) != label:
                return None
            footer = self._shell.scientific.frame_selector
            index = next((position for position, frame in enumerate(footer.exact_frames) if frame is current), -1)
            text = footer.itemText(index) if index >= 0 else ""
            return int(text) if text.isdigit() else None
        from ast import literal_eval
        try:  # a stored row: its receipt names its frame, 1-D mode and entry
            fields = {name: literal_eval(value) for name, value in
                      (part.split("=", 1) for part in label.split(";") if "=" in part)}
            frame, mode, entry = int(fields["frame"]), fields["mode"], fields.get("entry", "entry")
        except (KeyError, ValueError, SyntaxError, TypeError):
            return None
        labels = self._fit_labels(receipt.artifact, mode, entry)
        return labels.index(frame) + 1 if frame in labels else None

    def _fit_batch_targets(self, kind):
        from xdart.gui.analysis.snapshot_fit_host import FitTarget
        from xrd_tools.analysis.fit_sources import IntResultRows
        from xrd_tools.notebooks.inputs import int_frame_reference
        facts, reason = self._fit_batch_source(kind)
        if facts is None:
            raise ValueError(reason)
        path, mode, entry, unit = facts
        rows = IntResultRows(path, mode=mode, entry=entry, unit=unit)  # one chunk held as the worker reads them
        stem = Path(path).stem
        # the trend's x is each frame as Int numbers it, by place from 1 (item 14: "Fit Should also start from 1 like
        # Int"); the label stays the read's
        return tuple(FitTarget(f"{stem} frame {label}", lambda label=label: rows.snapshot(label), x=float(number),
                               reference=lambda label=label: int_frame_reference(rows.snapshot(label)))
                     for number, label in enumerate(rows.labels(), 1))  # the inventory only: a few ms

    def _fit_file_target(self, kind):
        """The window's file source as the host's current input (read on its worker)."""
        from xdart.gui.analysis.snapshot_fit_host import FitTarget
        from xrd_tools.analysis.fit_sources import IntResultRows, xye_fit_snapshot
        from xrd_tools.notebooks.inputs import int_frame_reference
        dialog = self._fit_dialog(kind)
        source = None if dialog is None else dialog.fit_source()
        if source is None:
            raise ValueError("FIT_SOURCE_REQUIRED: choose a file in the Source card, or fit Int's display")
        if source.kind == "xye":
            return FitTarget(Path(source.path).stem, lambda: xye_fit_snapshot(source.path, unit=source.unit))
        rows, frame = IntResultRows(source.path, mode=source.mode, entry=source.entry, chunk=1), source.frame
        labels = self._fit_source_labels(source)  # its x: the frame as Int numbers it (item 14)
        return FitTarget(f"{Path(source.path).stem} frame {frame}", lambda: rows.snapshot(frame),
                         x=float(labels.index(frame) + 1) if frame in labels else None,
                         reference=lambda: int_frame_reference(rows.snapshot(frame)))

    def _fit_scope(self, kind):
        """What a host's fit belongs to: the window's generation and its source (a file's pairs, or the displayed
        result's file, mode and unit); a fit of another is not adopted."""
        dialog = self._fit_dialog(kind)
        source = None if dialog is None else dialog.fit_source()
        facts = self._fit_batch_source(kind)[0] if source is None else None
        return (self._analysis_generation_for(kind), None if source is None else source.to_pairs(), facts)

    def _fit_source_changed(self, kind):
        """Another source: the window's shown input, fit and trend belong to the old one and go; the new one is shown
        at once (a file's frame read on the host, or Int's displayed trace)."""
        dialog, host = self._fit_dialog(kind), self._fit_hosts.get(kind)
        if dialog is None or host is None:
            return
        source, prior = dialog.fit_source(), self._fit_seen_sources.get(kind)
        self._fit_seen_sources[kind] = source
        if (source is not None and prior is not None and source.kind == prior.kind == "nexus"
                and (source.path, source.mode, source.entry) == (prior.path, prior.mode, prior.entry)
                and not dialog.source_row.reason):
            # another frame of the same result (item 14's Frame row): the shown frame and its fit go, the batch's rows
            # and trend stay (they cover every frame), and the frame is read at once
            dialog.source_row.select_frame(source.frame)
            from .analysis_mount import analysis_start_allowed
            if not analysis_start_allowed(self, except_host=host):
                host.forget_shown()
                dialog.status.setText(self._FIT_WAITS)
                return
            host.read_frame()
            return
        from .analysis_mount import cancel_owned
        setattr(self, f"_{kind}_generation", getattr(self, f"_{kind}_generation") + 1)
        if self._analysis_target == kind:
            cancel_owned(self._analysis_slot, self._analysis_identity)
        if kind == "peak":
            self._peak_result = None
        else:
            self._phase_result = None
        host.invalidate()
        dialog.set_batch_running(False)
        self._fit_follow.pop(kind, None)
        self._sync_fit_batch(kind)
        if source is not None and source.kind == "nexus":  # its own frames in the Frame row (item 14)
            dialog.source_row.set_frame_labels(() if dialog.source_row.reason else self._fit_source_labels(source))
        if source is None:
            self._sync_fit_frames(kind)
            self._refresh_fit_trace(kind)
        elif not dialog.source_row.reason:
            self._fit_window_action(kind, "reload", None)

    def _capture_source_template(self, kind):
        """Use displayed with a file source: the frame the window shows, named by its file, is the template."""
        dialog, host = self._fit_dialog(kind), self._fit_hosts.get(kind)
        snapshot = None if host is None else host.snapshot
        if snapshot is None:
            dialog.status.setText("Reload the source first: the frame it shows becomes the template.")
            return
        from xrd_tools.analysis.background_template import BackgroundTemplateSource
        selection = dict(snapshot.key.selection)
        source = (BackgroundTemplateSource("nexus", snapshot.key.path, frame=selection["frame"],
                                           mode=selection["mode"]) if "frame" in selection else
                  BackgroundTemplateSource("xye", snapshot.key.path, unit=selection["unit"]))
        dialog.background_template_row.restore((source, None))

    def _fit_export(self, kind, path):
        """Export: a held Fit all run's notebook, whatever Int shows now (NEXT-1212-RSM-FITTING R2-F1, his "Every
        window"); else a file source's notebook names its file and frames (the host); Int's display's, as before."""
        dialog, host = self._fit_dialog(kind), self._fit_hosts.get(kind)
        if dialog is None:
            return
        if host is not None and host.held_receipt is not None:
            host._export(path)
            return
        source = dialog.fit_source()
        if host is not None and source is not None:
            if source.kind == "nexus":
                host._export(path)  # the frame and every frame of its result, named
            else:  # an .xye file has no frames to batch: its notebook carries the one curve
                host._request("export", (host.current(),), Path(path))
            return
        from xdart.gui.analysis.fit_export import write_fit_notebook
        snapshot = dialog.export_snapshot()
        if snapshot is None:
            raise ValueError("FIT_INPUT_REQUIRED: load a scientific input first")
        write_fit_notebook(path, snapshot, kind, dialog.export_actions.settings())
        dialog.status.setText(f"Exported {path}")

    def _peak_analysis_action(self, action, values):
        if action == "close":
            self._analysis_dialog_closed("peak", self._peak_dialog); return
        if action == "reload": self._refresh_fit_trace("peak"); return
        if action == "capture_template": self._capture_template("peak"); return
        if action != "fit": return
        trace, anchor = self._capture_analysis_trace("peak")
        if trace is None: return
        from xrd_tools.analysis import DisplayedPeakFitPlan
        from .analysis_mount import analysis_request_facts, phase_wavelength_angstrom
        plan = DisplayedPeakFitPlan(trace, **values)
        identity = self._begin_analysis("peak", plan, self._peak_generation, anchor=anchor,
                                        request=analysis_request_facts(plan))
        self._admit_fit("peak", identity, trace, values, lambda: None if anchor is None else
                        phase_wavelength_angstrom(self._context_controller, anchor.frame))

    def _phase_analysis_action(self, action, values):
        if action == "close":
            self._analysis_dialog_closed("phase", self._phase_dialog); return
        if action == "reload": self._refresh_fit_trace("phase"); return
        if action == "capture_template": self._capture_template("phase"); return
        if action != "fit": return
        trace, anchor = self._capture_analysis_trace("phase")
        from .analysis_mount import phase_wavelength_angstrom
        wavelength = (None if anchor is None else phase_wavelength_angstrom(
            self._context_controller, anchor.frame))
        if trace is None: return
        from xrd_tools.analysis import DisplayedPhaseFitPlan
        plan = DisplayedPhaseFitPlan(trace, wavelength_angstrom=wavelength, **values)
        from .analysis_mount import analysis_request_facts
        identity = self._begin_analysis("phase", plan, self._phase_generation, anchor=anchor,
                                        request=analysis_request_facts(plan))
        self._admit_fit("phase", identity, trace, values, lambda: wavelength)

    def _admit_fit(self, kind, identity, trace, values, wavelength):
        """A fit started on this page's slot (``identity``; None: refused): its detached input, as the export would
        detach it, and its settings, kept until that fit is adopted or replaced."""
        if identity is None:
            return
        from xdart.gui.analysis.fit_export import plain_settings, snapshot_from_trace
        snapshot = snapshot_from_trace(trace, wavelength=wavelength(), settings=plain_settings(values))
        self._fit_admitted[kind] = (identity, snapshot, dict(values))

    def _bind_admitted_fit(self, dialog, admitted, identity):
        """The fit just adopted, bound to its window as it was admitted (its export and "Next fit" note)."""
        if dialog is not None and admitted is not None and admitted[0] is identity:
            dialog.bind_shown_fit(admitted[1], admitted[2])

    def _roi_analysis_signals(self, table, picker, signals):
        binding = self._roi_preview_binding
        if (not signals or self._scan_roi_dialog is None
                or self._scan_roi_dialog._roi_preview_waiting
                or self._scan_roi_dialog._vnext_table_result is not table
                or self._scan_roi_dialog._roi_dialog is not picker
                or binding is None or binding[0] is not table
                or binding[-1] is not picker): return
        from .analysis_mount import analysis_request_facts
        from xrd_tools.analysis.scan_operations import RoiScanPlan
        plan = RoiScanPlan.from_table(table, signals=tuple(signals),
                                     mask_saturation=picker.mask_saturated())
        self._begin_analysis("roi_scan", plan, self._scan_roi_generation,
            target="scan_roi", request=analysis_request_facts(
                plan, picker=(*binding[1:-1], id(picker))))

    def _consume_metadata_update(
        self, update: OperationUpdate, process: MetadataProcess,
    ) -> WorkspaceRefreshEffect:
        captured = process.request
        dialog = self._metadata_dialog_for(captured.dialog)
        current = self._metadata_operations.process_is_current(
            process,
            current_request=self._current_analysis_request(
                captured.kind, captured.target,
            ),
            current_context=self._metadata_context_stamp(),
        )
        newer = self._metadata_operations.has_newer_request(process)
        if update.terminal is None:
            if (
                update.progress is not None
                and current
                and not update.stale
                and not newer
            ):
                message = (
                    f"Analysis: {update.progress.stage} "
                    f"{update.progress.completed}/{update.progress.total}"
                )
                self._notice(message)
                self._set_metadata_dialog_status(captured.dialog, message)
            return WorkspaceRefreshEffect.DIALOG

        from xrd_tools.analysis.scan_operations import (
            AnalysisDisposition,
            MetadataTableRequalificationResult,
            MetadataTableResult,
        )
        terminal_payload = update.terminal.payload
        if (
            current
            and not update.stale
            and not newer
            and captured.kind == "metadata"
            and captured.target == "scan_roi"
            and type(terminal_payload) is MetadataTableResult
            and terminal_payload.disposition is AnalysisDisposition.REFUSED
            and terminal_payload.code == "SOURCE_SELECTION_REQUIRED"
            and dialog is not None
        ):
            self._metadata_operations.finish(update.identity)
            self._roi_preview_binding = self._scan_roi_result = None
            dialog.clear_vnext_metadata()
            if terminal_payload.candidates:
                dialog.source_widget.set_external_candidates(
                    terminal_payload.candidates,
                )
            message = "Choose one headless-qualified source."
            self._notice(message)
            return self._finish_metadata_refresh(captured.dialog, message)

        from .analysis_mount import (
            analysis_result_matches,
            retention_admission,
            terminal_adoption,
        )
        payload, diagnostic = terminal_adoption(update, current=current)
        candidate = captured.candidate
        requalification = captured.kind == "metadata_requalification"
        if requalification:
            valid = (
                type(payload) is MetadataTableRequalificationResult
                and type(candidate) is MetadataTableResult
                and payload.receipt == candidate.receipt
                and payload.table_fingerprint == candidate.table_fingerprint
                and analysis_result_matches(candidate, captured.request)
            )
            if valid:
                payload = candidate
            else:
                payload, diagnostic = (
                    None,
                    diagnostic
                    or "P3_7_ANALYSIS_RESULT_IDENTITY_MISMATCH",
                )
        elif payload is not None and not analysis_result_matches(
            payload, captured.request,
        ):
            payload = None
            diagnostic = "P3_7_ANALYSIS_RESULT_IDENTITY_MISMATCH"

        if self._metadata_operations.finish(update.identity) is not process:
            return WorkspaceRefreshEffect.NONE
        if newer:
            # A later request owns both initial and requalified precedence.
            return WorkspaceRefreshEffect.DIALOG
        if payload is None:
            self._notice(diagnostic)
            return self._finish_metadata_refresh(
                captured.dialog, diagnostic,
            )
        if not requalification:
            identity = self._submit_metadata(
                None,
                target=captured.target,
                request=captured.request,
                candidate=payload,
            )
            if (
                identity is None
                and self._metadata_operations.deferred is None
            ):
                return self._finish_metadata_refresh(captured.dialog)
            return WorkspaceRefreshEffect.DIALOG

        retained = {
            "metadata": self._metadata_result,
            "scan_roi": None,
            "peak": self._peak_result,
            "phase": self._phase_result,
        }
        admitted, reason = retention_admission(
            retained, "metadata", payload,
        )
        if not admitted:
            self._notice(reason)
            return self._finish_metadata_refresh(captured.dialog, reason)
        self._roi_preview_binding = None
        self._metadata_result = payload
        self._scan_roi_result = None
        if captured.target == "metadata" and dialog is not None:
            dialog.adopt_result(payload)
            if self._scan_roi_dialog is not None:
                self._scan_roi_dialog.clear_vnext_metadata()
        elif captured.target == "scan_roi" and dialog is not None:
            dialog.set_vnext_metadata(payload, auto_open_roi=True)
        self._notice("")
        return self._finish_metadata_refresh(captured.dialog)

    def _consume_analysis_update(self, update):
        metadata = self._metadata_operations.active
        if (
            type(update) is OperationUpdate
            and metadata is not None
            and update.identity is metadata.identity
        ):
            return self._consume_metadata_update(update, metadata)
        if (
            type(update) is not OperationUpdate
            or update.identity is not self._analysis_identity
        ):
            return WorkspaceRefreshEffect.NONE
        if update.terminal is None:
            if update.progress is not None:
                message = (
                    f"Analysis: {update.progress.stage} "
                    f"{update.progress.completed}/{update.progress.total}"
                )
                self._notice(message)
                if self._analysis_target == "scan_roi" and self._scan_roi_dialog is not None:
                    self._scan_roi_dialog.status.setText(message)
            return WorkspaceRefreshEffect.FULL

        kind, target = self._analysis_kind, self._analysis_target
        request = self._analysis_request
        identity = update.identity
        fit_admission = self._fit_admitted.pop(kind, None) if kind in {"peak", "phase"} else None
        current = self._analysis_generation == self._analysis_generation_for(
            target,
        )
        current = bool(
            current
            and request is not None
            and request == self._current_analysis_request(kind, target)
        )
        if kind in {"peak", "phase"}:
            from .analysis_mount import display_anchor_matches
            current = current and display_anchor_matches(
                self,
                self._analysis_anchor,
                self._analysis_fingerprint,
                self._analysis_generation,
            )
        from .analysis_mount import (
            analysis_result_matches,
            retention_admission,
            terminal_adoption,
        )
        payload, diagnostic = terminal_adoption(update, current=current)
        if payload is not None and not analysis_result_matches(payload, request):
            payload = None
            diagnostic = "P3_7_ANALYSIS_RESULT_IDENTITY_MISMATCH"
        self._analysis_identity = self._analysis_kind = self._analysis_target = None
        self._analysis_generation = self._analysis_anchor = None
        self._analysis_request = None
        self._analysis_fingerprint = ""
        if kind in {"peak", "phase"}:
            self._sync_fit_frames(kind)
        if target == "scan_roi" and self._scan_roi_dialog is not None:
            self._scan_roi_dialog.set_analysis_busy()
        if payload is None:
            if kind in {"peak", "phase"} and current and not update.stale and update.terminal is not None:
                # a refusal of the current template names why on the shared template row (NEXT-128-PEAK-FIT)
                fit_dialog = self._peak_dialog if kind == "peak" else self._phase_dialog
                if fit_dialog is not None and update.terminal.payload is not None:
                    fit_dialog.background_template_row.refuse(update.terminal.payload)
            if target == "scan_roi" and self._scan_roi_dialog is not None:
                self._scan_roi_dialog.show_status(diagnostic)
                terminal_payload = None if update.terminal is None else update.terminal.payload
                details = tuple(getattr(terminal_payload, "diagnostics", ())) if current and not update.stale else ()
                self._scan_roi_dialog.set_help_diagnostic(diagnostic, details)
            if kind == "roi_preview" and current and self._scan_roi_dialog is not None:
                dialog = self._scan_roi_dialog
                dialog._roi_preview_waiting = False
                picker = dialog._roi_dialog
                dialog._roi_preview_label = None if picker is None else picker._frame_label
                if picker is not None: picker.set_preview_pending(message=diagnostic)
                dialog.refresh_roi_cursor("raw preview unavailable: " + diagnostic)
            self._notice(diagnostic)
            return WorkspaceRefreshEffect.FULL

        retained = {
            "metadata": self._metadata_result,
            "scan_roi": self._scan_roi_result,
            "peak": self._peak_result,
            "phase": self._phase_result,
        }
        replacing = (
            "scan_roi"
            if kind in {"scan_plot", "roi_preview", "roi_scan"}
            else kind
        )
        dialog = self._scan_roi_dialog
        if dialog is not None:
            retained.pop("scan_roi")
            retained.update(scan_plot=dialog._vnext_scan_result, roi_scan=dialog._vnext_roi_result,
                            roi_preview=dialog._vnext_preview_result)
            if replacing == "scan_roi": replacing = kind
        admitted, reason = retention_admission(retained, replacing, payload)
        if not admitted:
            if target == "scan_roi" and self._scan_roi_dialog is not None:
                self._scan_roi_dialog.show_status(reason)
                self._scan_roi_dialog.set_help_diagnostic(reason)
            if kind == "roi_preview" and self._scan_roi_dialog is not None:
                self._scan_roi_dialog._roi_preview_waiting = False
                picker = self._scan_roi_dialog._roi_dialog
                if picker is not None: picker.set_preview_pending(message=reason)
            self._notice(reason)
            return WorkspaceRefreshEffect.FULL
        if kind == "roi_preview" and self._scan_roi_dialog is not None:
            picker = self._scan_roi_dialog._roi_dialog
            if picker is not None and not picker.adopt_preview(payload.image, payload.label):
                self._scan_roi_dialog._roi_preview_waiting = False
                self._scan_roi_dialog._roi_preview_label = picker._frame_label
                return WorkspaceRefreshEffect.FULL
        if kind == "scan_plot":
            self._scan_roi_result = payload
            if self._scan_roi_dialog is not None: self._scan_roi_dialog.set_vnext_scan_result(payload, request[2])
        elif kind == "roi_preview":
            self._scan_roi_result = payload
            if self._scan_roi_dialog is not None and payload.image is not None:
                self._scan_roi_dialog._vnext_preview_result = payload
                self._scan_roi_dialog.set_help_diagnostic(payload.code, payload.diagnostics)
                table = self._scan_roi_dialog._vnext_table_result
                created = self._scan_roi_dialog._roi_dialog is None
                picker = self._scan_roi_dialog.mount_roi_view(payload)
                picker._frame_labels = tuple(payload.labels)
                picker.set_preview_pending()
                if created:
                    picker.sigCompute.connect(lambda signals, p=picker:
                        self._roi_analysis_signals(self._scan_roi_dialog._vnext_table_result, p, signals))
                    picker.sigPreviewFrame.connect(lambda label, p=picker:
                        self._request_roi_preview_frame(self._scan_roi_dialog._vnext_table_result, p, label))
                self._scan_roi_dialog._roi_preview_label = payload.label
                self._scan_roi_dialog._roi_preview_waiting = False
                self._roi_preview_binding = (table, payload.receipt,
                    payload.table_fingerprint, payload.result_fingerprint,
                    payload.label, tuple(payload.labels), picker)
                picker.show()
                self._scan_roi_dialog.refresh_roi_cursor()
        elif kind == "roi_scan":
            self._scan_roi_result = payload
            if self._scan_roi_dialog is not None:
                self._scan_roi_dialog.set_vnext_roi_result(payload)
        elif kind == "peak":
            self._peak_result = payload
            if self._peak_dialog is not None: self._peak_dialog.set_vnext_result(payload)
            self._bind_admitted_fit(self._peak_dialog, fit_admission, identity)
        else:
            self._phase_result = payload
            if self._phase_dialog is not None: self._phase_dialog.set_vnext_result(payload)
            self._bind_admitted_fit(self._phase_dialog, fit_admission, identity)
        if kind in {"peak", "phase"}:  # a single fit leaves a held batch's rows, and says so (item 14, R7 F5)
            host = (getattr(self, "_fit_hosts", None) or {}).get(kind)
            if host is not None and host.holds_batch:
                host.note_batch_kept()
        self._notice("")
        return WorkspaceRefreshEffect.FULL

    @staticmethod
    def _background_domain(mode: str) -> str | None:
        return {"Int 1D": "integrated_1d", "Int 1D (XYE)": "integrated_1d", "Int 2D": "integrated_2d", "1D Viewer": "integrated_1d", "2D Viewer": "raw"}.get(mode)

    def _background_key(self, plan, stamp, mode: str, target_facts) -> tuple[object, ...]:
        return (stamp.context_token, stamp.display_generation, plan.domain, mode,
                "raw" if plan.domain == "raw" else "integrated",
                plan.contributor_ids, plan.value_shapes, plan.axis_shapes, target_facts,
                self._background_scan_scope() if plan.domain == "integrated_2d" else None)

    def _background_scan_scope(self):
        controller = self._context_controller
        selection, frame = controller.selection, controller.navigation.current
        if selection is None or frame is None:
            return None
        return selection.context_token, frame.source_scan, frame.artifact

    def _background_contributors(self, domain):
        """The payloads Set BG averages: the selected frames' (and pins'), as the context projects them; in Browse a
        selected frame the cache drew but the context holds no payload for takes the detached copy the last Browse
        1-D display adopted (his pick "In 1.2.18" for "Set BG refuses a two-frame Browse selection right after a Live
        Run"), matched by the frame key itself and only within that Browse context. () when a selected frame has
        neither. One authority for the Set and its adoption, so their keys match."""
        controller = self._context_controller
        payloads = controller.project_background_contributors(self._preferences.slice_pins)
        held = getattr(self, "_browse_1d_detached", None)
        selection = getattr(controller, "selection", None)
        if (payloads or domain != "integrated_1d" or held is None or selection is None
                or selection.kind is not ContextKind.BROWSE or self._preferences.slice_pins):
            return payloads
        plan, detached = held
        if controller.browse_pending or not controller.browse_1d_plan_is_current(plan):
            return ()
        by_id = {id(payload.frame_key): payload for payload in detached}
        contributors = []
        for frame in controller.navigation.selected:
            payload = by_id.get(id(frame))
            if payload is None or payload.frame_key is not frame:
                return ()
            contributors.append(payload)
        return tuple(contributors)

    def _background_action(self) -> None:
        owner, operations = self._background_owner, self._workspace_operations
        if self._analysis_operation_busy():
            self._notice(
                "Display background is unavailable while analysis is active."
            )
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )
            return
        background_cancel = (
            self._background_identity is not None
            and operations.current_identity is self._background_identity
        )
        if self._experiment_operation_busy() and not background_cancel:
            self._notice("Display background is unavailable while another operation is active.")
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )
            return
        if owner.phase in {"RESERVED", "STAGED", "ACTIVE", "CLEANUP_PENDING"}:
            self._release_display_background(); self._notice("Clearing display background…")
            self._refresh_shell(); return
        mode = self._intents.snapshot().thaw().processing_mode
        domain = self._background_domain(mode)
        controller = self._context_controller; selected = controller.navigation.selected
        payloads = ScatteringWorkspace._background_contributors(self, domain)
        norm_channel = resolve_norm_presentation(
            controller.norm_aggregate, self._preferences.norm_channel, selected)[2]
        prepared = None if domain is None else prepare_background_plan(
            payloads, domain, controller.navigation.current,
            contributor_count=len(selected), norm_channel=norm_channel,
            image_axis=self._preferences.image_axis)
        if prepared is None:
            self._notice("Select at least one display frame before setting background." if not selected else
                         "Set 2D BG takes the maps of the frames shown with their images: in Browse, select one "
                         "frame." if domain == "integrated_2d" and len(selected) > 1 else
                         "Display background needs every selected frame's pattern: wait for the selection to draw, "
                         "or select fewer frames.")
            self._refresh_shell(); return
        plan, contributors, keys, targets, target_facts = prepared
        stamp = self._operation_context_stamp()
        active_key = self._background_key(plan, stamp, mode, target_facts)
        reservation = owner.reserve(plan, contributors, stamp=stamp,
            active_key=active_key, projection_keys=keys,
            projection_shapes=tuple(target[0].shape for target in targets), norm_channel=norm_channel,
            contributor_divisors=(tuple(target[2] for target in targets[:len(contributors)])
                                  if domain == "integrated_1d" and norm_channel else ()))
        if reservation is None:
            self._notice("Display background exceeds its standalone 512 MiB workspace.")
            self._refresh_shell(); return
        identity = operations.begin_background(
            plan, stamp, owner, reservation
        )
        if identity is None:
            owner.abort(reservation, "START_REFUSED")
            self._notice("Display background operation was not started."); return
        self._background_identity = identity
        self._notice("Computing display background…"); self._refresh_shell(); self._ensure_timer()

    def _consume_background_update(self, update: object) -> bool:
        if type(update) is not OperationUpdate or update.identity is not self._background_identity:
            return False
        if update.terminal is None:
            if update.progress is not None: self._notice("Display background: aggregate…")
            return True
        self._background_identity = None; terminal = update.terminal; receipt = terminal.payload
        if (update.stale or terminal.status is not OperationTerminalStatus.RETURNED
                or type(receipt) is not DisplayBackgroundTransferReceipt):
            self._notice("Display background cancelled." if terminal.status is OperationTerminalStatus.CANCELLED
                         else "Display background was not adopted."); return True
        mode = self._intents.snapshot().thaw().processing_mode
        controller = self._context_controller; selected = controller.navigation.selected
        norm_channel = resolve_norm_presentation(
            controller.norm_aggregate, self._preferences.norm_channel, selected)[2]
        prepared = prepare_background_plan(
            ScatteringWorkspace._background_contributors(self, receipt.domain),
            receipt.domain, controller.navigation.current,
            contributor_count=len(selected), norm_channel=norm_channel,
            image_axis=self._preferences.image_axis)
        valid = prepared is not None and self._background_key(
            prepared[0], self._operation_context_stamp(), mode, prepared[4]) == receipt.active_key
        targets = () if not valid else prepared[3]
        if not valid or not self._background_owner.promote(receipt, targets):
            self._background_owner.abort(receipt.reservation, "ADOPTION_FAILED")
            self._notice("Display background context changed before adoption."); return True
        self._shell.scientific.expect_display_background(receipt.active_key)
        self._shell.scientific.follow_display_background(self._background_owner.follow_trace)
        self._context_controller.reseed_background_projection()
        self._notice("Display background set."); return True

    def _release_display_background(self) -> bool:
        prior = self._background_owner.phase
        projection = self._background_owner.projection(); receipt = None
        if projection is not None:
            self._last_scientific_projection = None
            receipt = self._shell.scientific.release_display_background(projection[2])
        if self._background_owner.release(receipt):
            if prior not in {"EMPTY", "RELEASED"}: self._context_controller.reseed_background_projection()
            self._background_identity = None; return True
        identity = self._background_identity
        if identity is not None and self._workspace_operations.current_identity is identity:
            self._workspace_operations.cancel(identity)
        self._ensure_timer(); return False

    def _calibrate_action(self) -> None:
        operations = self._workspace_operations
        authored = self._authored_assets
        identity = authored.operation_identity
        if (authored.phase is AuthoredAssetPhase.RUNNING
                and authored.asset == "poni"
                and identity is not None
                and operations.current_identity is identity):
            accepted = operations.cancel(identity)
            self._notice("Cancelling calibration…" if accepted else "Calibration cancellation was not accepted.")
            self._refresh_shell(); return
        if not self._commit_focused_control_edit_for_run(): return
        phase = self._lifecycle.phase
        permitted = phase is RunPhase.IDLE or phase is RunPhase.FAILED and self._lifecycle.reset_permitted
        if self._closing or self._closed or self._admission_state is not None or self._mutating_operation_busy() or not permitted:
            self._notice("Calibration is unavailable while another operation is active.")
            self._refresh_shell(); return
        if resolve_calibration_executable() is None:
            self._notice("Calibration is unavailable: pyFAI-calib2 is not on PATH.")
            self._refresh_shell(); return
        snapshot = self._intents.snapshot(); start = browse_start_dir("", fallback=snapshot.thaw().project_root)
        try:
            selected = self._authoring_source_chooser("poni", start)
        except Exception as error:
            self._error_notice("Calibration chooser failed", error); return
        if type(selected) is not str or not selected: return
        phase = self._lifecycle.phase
        if self._closing or self._closed or self._admission_state is not None or self._mutating_operation_busy() or phase not in {RunPhase.IDLE, RunPhase.FAILED} or phase is RunPhase.FAILED and not self._lifecycle.reset_permitted:
            self._notice("Calibration context changed while choosing input."); return
        snapshot = self._intents.snapshot()
        try:
            request = prepare_calibration_request(selected)
        except (OSError, ValueError) as error:
            self._authoring_error("Calibration not started", str(error)); return
        remember_browse_path(request.source_path)
        stamp = self._operation_context_stamp(snapshot.revision)
        identity = operations.begin_calibrate(request, stamp)
        if identity is None:
            self._notice("Calibration operation was not started."); return
        transition = authored.adopt_operation("poni", request, stamp, identity)
        if authored.operation_identity is not identity:
            operations.cancel(identity)
            self._notice("Calibration operation lost authored-asset custody.")
            self._ensure_timer(); return
        self._apply_authored_asset_transition(transition)
        self._notice(f"Calibrating from {os.path.basename(request.source_path)}…")

    def _mask_action(self) -> None:
        operations = self._workspace_operations
        authored = self._authored_assets
        identity = authored.operation_identity
        if (authored.phase is AuthoredAssetPhase.RUNNING
                and authored.asset == "mask"
                and identity is not None
                and operations.current_identity is identity):
            accepted = operations.cancel(identity); self._notice("Cancelling mask…" if accepted else "Mask cancellation was not accepted.")
            self._refresh_shell(); return
        if not self._commit_focused_control_edit_for_run(): return
        phase = self._lifecycle.phase
        permitted = phase is RunPhase.IDLE or phase is RunPhase.FAILED and self._lifecycle.reset_permitted
        if self._closing or self._closed or self._admission_state is not None or self._mutating_operation_busy() or not permitted:
            self._notice("Mask creation is unavailable while another operation is active."); self._refresh_shell(); return
        if resolve_mask_executable() is None:
            self._notice("Mask creation is unavailable: pyFAI-drawmask is not on PATH."); self._refresh_shell(); return
        snapshot = self._intents.snapshot(); start = browse_start_dir("", fallback=snapshot.thaw().project_root)
        try:
            selected = self._authoring_source_chooser("mask", start)
        except Exception as error:
            self._error_notice("Mask chooser failed", error); return
        if type(selected) is not str or not selected: return
        phase = self._lifecycle.phase
        if self._closing or self._closed or self._admission_state is not None or self._mutating_operation_busy() or phase not in {RunPhase.IDLE, RunPhase.FAILED} or phase is RunPhase.FAILED and not self._lifecycle.reset_permitted:
            self._notice("Mask context changed while choosing input."); return
        snapshot = self._intents.snapshot(); intent = snapshot.thaw()
        try: request = prepare_mask_request(selected, current_poni=str(intent.poni_file or ""), current_mask=str(intent.mask_file or ""))
        except (OSError, ValueError) as error:
            self._authoring_error("Make Mask not started", str(error)); return
        remember_browse_path(request.source_path); self._notice(f"Preparing {os.path.basename(request.source_path)}…")
        stamp = self._operation_context_stamp(snapshot.revision)
        identity = operations.begin_mask(request, stamp)
        if identity is None:
            self._notice("Mask operation was not started."); return
        transition = authored.adopt_operation("mask", request, stamp, identity)
        if authored.operation_identity is not identity:
            operations.cancel(identity)
            self._notice("Mask operation lost authored-asset custody.")
            self._ensure_timer(); return
        self._apply_authored_asset_transition(transition)
        self._notice(f"Making {os.path.basename(request.final_path)}…")

    def _open_warning(self, title: str, detail: str) -> None:
        """The page's warning notification: a window-modal box with *title* as its text, *detail* below it."""
        if self._closing or self._closed:
            return
        dialog = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Icon.Warning, title, title,
            QtWidgets.QMessageBox.StandardButton.Ok, self,
        )
        dialog.setInformativeText(detail)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.open()

    def _authoring_error(self, title: str, detail: str) -> None:
        _LOG.warning("%s: %s", title, detail)
        self._notice(f"{title}: {detail}")
        if self._closing or self._closed:
            return
        self._open_warning(title, detail)
        self._refresh_shell(preserve_display=True, preserve_scientific=True)

    def _apply_authored_asset_transition(
        self, transition: AuthoredAssetTransition,
    ) -> None:
        if type(transition) is not AuthoredAssetTransition:
            return
        adoption = transition.adoption
        if (
            adoption is not None
            and type(adoption.result)
            in {IntentCommitAccepted, IntentRecaptureRequired}
        ):
            self._reconcile_snapshot(
                adoption.before, adoption.result.snapshot,
            )
            if adoption.remember_path:
                remember_browse_path(adoption.path)
        if transition.error:
            self._authoring_error("Experiment tool failed", transition.notice)
        elif transition.notice:
            _LOG.info("%s", transition.notice)
            self._notice(transition.notice)
        if transition.warning:
            _LOG.warning("Temporary folder left behind: %s", transition.warning)
            self._open_warning("Mask saved; temporary folder left behind", transition.warning)
        if transition.cancel_identity is not None:
            self._workspace_operations.cancel(transition.cancel_identity)
        issue = transition.issue
        if issue is not None:
            dialog = _AuthoredAssetDialog(issue.asset, issue.paths, self)
            self._authored_asset_dialog = dialog
            self._authored_asset_dialog_identity = issue.identity
            identity = issue.identity
            dialog.acceptRequested.connect(
                lambda path, i=identity, d=dialog:
                self._accept_authored_asset(i, d, path)
            )
            dialog.chooseRequested.connect(
                lambda i=identity, d=dialog:
                self._choose_another_authored_asset(i, d)
            )
            dialog.cancelRequested.connect(
                lambda i=identity, d=dialog:
                self._cancel_authored_asset(i, d)
            )
            dialog.destroyed.connect(
                lambda _object=None, i=identity, d=dialog:
                self._authored_asset_dialog_destroyed(i, d)
            )
        if transition.dialog is not None:
            self._apply_authored_asset_dialog_command(transition.dialog)
        if self._closing or self._closed:
            return
        if transition.refresh is AuthoredAssetRefreshEffect.CONTROLS:
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )
            self._ensure_timer()
        elif transition.refresh is AuthoredAssetRefreshEffect.DIALOG:
            self._ensure_timer()
        if transition.asset_set is not None:
            asset, path = transition.asset_set
            label = "Mask File" if asset == "mask" else "PONI File"
            description = "mask" if asset == "mask" else "calibration"
            dialog = QtWidgets.QMessageBox(
                QtWidgets.QMessageBox.Icon.Information, f"{label} updated",
                f"{label} has been set to the newly saved {description}.",
                QtWidgets.QMessageBox.StandardButton.Ok, self,
            )
            dialog.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            dialog.setInformativeText(path)
            dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dialog.open()

    def _apply_authored_asset_dialog_command(
        self, command: AuthoredAssetDialogCommand,
    ) -> None:
        dialog = self._authored_asset_dialog
        if (dialog is None
                or command.identity is not self._authored_asset_dialog_identity):
            return
        if command.effect is AuthoredAssetDialogEffect.OPEN:
            dialog.open()
            (dialog.accept_button if dialog.accept_button.isEnabled()
             else dialog.choose_button).setFocus(
                QtCore.Qt.FocusReason.OtherFocusReason,
            )
            dialog.raise_(); dialog.activateWindow()
        elif command.effect is AuthoredAssetDialogEffect.CLOSE:
            dialog.close_inert()
        elif command.effect is AuthoredAssetDialogEffect.SET_BUSY:
            dialog.set_busy(True)
        elif command.effect is AuthoredAssetDialogEffect.SET_IDLE:
            dialog.set_busy(False)

    def _advance_authored_asset_confirmation(self) -> None:
        authored = self._authored_assets
        stamp = self._operation_context_stamp()
        if authored.phase is AuthoredAssetPhase.TERMINAL_READY:
            request = authored.saved_asset_validation_request(stamp)
            if request is not None:
                self._begin_authored_validation(None, None, request)
                return
            if authored.phase is not AuthoredAssetPhase.TERMINAL_READY:
                self._apply_authored_asset_transition(
                    AuthoredAssetTransition(
                        AuthoredAssetRefreshEffect.CONTROLS,
                        "Experiment changed; saved asset was not selected.",
                    )
                )
                return
            evidence = authored.evidence_identity
            if evidence is not None:
                self._apply_authored_asset_transition(
                    authored.issue_confirmation(evidence, stamp)
                )
            return
        if (authored.phase is AuthoredAssetPhase.CONFIRM_ISSUED
                and authored.dialog_identity
                is self._authored_asset_dialog_identity):
            identity = authored.dialog_identity
            if identity is not None:
                self._apply_authored_asset_transition(
                    authored.present_confirmation(identity, stamp)
                )

    def _authored_asset_dialog_destroyed(
        self, identity: AuthoredAssetDialogIdentity,
        dialog: _AuthoredAssetDialog,
    ) -> None:
        if (identity is not self._authored_asset_dialog_identity
                or dialog is not self._authored_asset_dialog):
            return
        self._authored_asset_dialog = None
        self._authored_asset_dialog_identity = None
        self._apply_authored_asset_transition(
            self._authored_assets.detach_dialog(identity)
        )

    def _cancel_authored_asset(
        self, identity: AuthoredAssetDialogIdentity,
        dialog: _AuthoredAssetDialog,
    ) -> None:
        if (identity is not self._authored_asset_dialog_identity
                or dialog is not self._authored_asset_dialog):
            return
        self._apply_authored_asset_transition(
            self._authored_assets.cancel_confirmation(identity)
        )

    def _accept_authored_asset(
        self, identity: AuthoredAssetDialogIdentity,
        dialog: _AuthoredAssetDialog, path: str,
    ) -> None:
        if (identity is not self._authored_asset_dialog_identity
                or dialog is not self._authored_asset_dialog):
            return
        request = self._authored_assets.validation_request(
            identity, path, self._operation_context_stamp(),
        )
        if request is None:
            self._apply_authored_asset_transition(
                self._authored_assets.cancel_confirmation(identity)
            )
            return
        self._begin_authored_validation(identity, dialog, request)

    def _choose_another_authored_asset(
        self, identity: AuthoredAssetDialogIdentity,
        dialog: _AuthoredAssetDialog,
    ) -> None:
        authored = self._authored_assets
        if (identity is not self._authored_asset_dialog_identity
                or dialog is not self._authored_asset_dialog
                or authored.phase is not AuthoredAssetPhase.CONFIRM_PRESENTED):
            return
        asset = authored.asset
        directory = authored.source_directory
        if asset not in {"poni", "mask"} or directory is None:
            return
        chooser = self._control_path_chooser
        control = PONI_FILE if asset == "poni" else MASK_FILE
        intent = self._intents.snapshot().thaw()
        current_value = intent.poni_file if asset == "poni" else intent.mask_file
        current = "" if current_value is None else str(current_value)
        try:
            selected = (chooser(control, current, directory)
                        if chooser is not None else
                        next(iter(file_dialogs.ask(
                            dialog,
                            "Choose existing PONI" if asset == "poni"
                            else "Choose existing detector mask",
                            start=directory,
                            file_filter=PONI_FILTER if asset == "poni" else MASK_FILTER,
                        )), ""))
        except Exception as error:
            self._error_notice("Asset chooser failed", error); return
        if type(selected) is not str or not selected:
            return
        request = authored.validation_request(
            identity, selected, self._operation_context_stamp(),
        )
        if request is None:
            self._apply_authored_asset_transition(
                authored.cancel_confirmation(identity)
            )
            return
        self._begin_authored_validation(identity, dialog, request)

    def _begin_authored_validation(
        self, identity: AuthoredAssetDialogIdentity | None,
        dialog: _AuthoredAssetDialog | None, request: object,
    ) -> None:
        if (identity is not self._authored_asset_dialog_identity
                or dialog is not self._authored_asset_dialog
                or self._workspace_operations.owned):
            self._notice("Asset validation operation was not started.")
            return
        operation_identity = self._workspace_operations.begin_asset_validation(
            request, self._operation_context_stamp(),
        )
        if operation_identity is None:
            self._notice("Asset validation operation was not started.")
            return
        transition = self._authored_assets.adopt_validation(
            identity, request, operation_identity,
        )
        if self._authored_assets.operation_identity is not operation_identity:
            self._workspace_operations.cancel(operation_identity)
            self._notice("Asset validation lost authored-asset custody.")
            self._ensure_timer(); return
        self._apply_authored_asset_transition(transition)

    def _consume_authored_asset_update(self, update: object) -> bool:
        authored = self._authored_assets
        if (type(update) is not OperationUpdate
                or update.identity is not authored.operation_identity):
            return False
        self._apply_authored_asset_transition(
            authored.consume_operation_update(
                update, self._operation_context_stamp(),
            )
        )
        return True

    @staticmethod
    def _reintegrate_preparation(intent, dimension) -> dict[str, object]:
        bai = jsonable_run_value(getattr(intent, f"bai_{dimension}_args"), path="reintegrate.selected_plan.bai_args") if type(dimension) is str and dimension in {"1d", "2d"} else (_ for _ in ()).throw(ValueError("Reintegrate dimension is unsupported")); (None if type(bai) is dict else (_ for _ in ()).throw(ValueError("current integration settings are malformed")))
        bai.pop(f"gi_mode_{dimension}", None); mode = getattr(intent.gi, f"mode_{dimension}"); workers = intent.max_cores
        # Reintegration produces ONE selected mode; the Run-only companion
        # selection is not part of its science.
        bai.pop(GI_COMPANION_MODES_2D_ARG, None)
        if type(mode) is not str or mode not in ({"q_total", "q_ip", "q_oop", "exit_angle", "chi_gi"} if dimension == "1d" else {"qip_qoop", "q_chi", "exit_angles"}): raise ValueError("current integration mode is unsupported")
        if type(workers) is not int or workers < 1: raise ValueError("current core request is invalid")
        return {"api_version": 1,
            "selected_plan": {"version": 1, "dimension": dimension, "bai_args": bai, "gi_mode": mode},
            "requested_shared_science": {"version": 1, "kind": "persisted_target"},
            "resource_policy": {"version": 1, "kind": "resolve", "envelope_bytes": None,
                                "requests": {"workers": workers}}}

    def _capture_current_loaded_browse(self):
        context = self._context_controller.browse_context
        request = None if context is None else context.load_request
        return (
            None
            if type(request) is not BrowseLoadRequest
            else self._context_controller.capture_loaded_browse(request)
        )

    def _qualify_external_nexus(
        self, *, validate_disk: bool, browsed: str | None = None,
    ) -> ExternalNexusQualification:
        """Return only a fresh processed Browse or ready 2-D Viewer target, or with ``browsed`` the file
        double-clicked in Browse (NEXT-1212-NEXPY-DOUBLE-CLICK): the click before it may still be loading it, so
        the loaded result is not the one asked for."""

        if type(validate_disk) is not bool:
            raise TypeError("external NeXus validation flag must be exact")
        if self._closing or self._closed:
            self._external_nexus_refusal = None
            return ExternalNexusQualification.refused(
                "The workspace is closing; external viewers are unavailable."
            )
        controller = self._context_controller
        capture = self._capture_current_loaded_browse()
        target = None
        viewer_revision = None
        held = self._external_nexus_refusal
        held_is_current = (
            type(capture) is LoadedBrowseCapture
            and type(held) is tuple
            and len(held) == 2
            and type(held[0]) is LoadedBrowseCapture
            and type(held[1]) is ExternalNexusQualification
            and held[1].target is None
            and held[0].is_exactly(capture)
        )
        if not held_is_current:
            self._external_nexus_refusal = None
            held = None
        if self._workspace_operations.busy:
            return ExternalNexusQualification.refused(
                "A workspace operation is active; wait for it to finish."
            )
        if self._lifecycle.phase not in {RunPhase.IDLE, RunPhase.FAILED}:
            return ExternalNexusQualification.refused(
                "An acquisition writer is active; wait for it to finish."
            )
        if browsed is not None:
            return qualify_browsed_nexus(browsed)
        if type(capture) is LoadedBrowseCapture:
            target = capture.target
        else:
            context = controller.viewer_2d_context
            catalog = controller._runtime._viewer_2d_catalog
            selection = controller.selection
            current = controller.navigation.current
            frame = controller.viewer_2d_frame
            if (
                controller.viewer_2d_owned
                and type(context) is Viewer2DContext
                and context is controller._runtime._viewer_2d
                and context.state is Viewer2DState.READY
                and type(catalog) is Viewer2DArtifactCatalog
                and catalog.canonical_path == context.original_path
                and catalog.format_name == "hdf5-processed"
                and type(selection) is DisplaySelection
                and selection.kind is ContextKind.VIEWER_2D
                and selection.names(context)
                and current is not None
                and controller.owns_frame(current)
                and frame is not None
                and frame.label == current.local_frame_label
            ):
                target = context.original_path
                viewer_revision = catalog.primary_revision
        if target is None:
            return ExternalNexusQualification.refused(
                "Select one stable current processed .nexus file in Browse or 2D Viewer."
            )
        if held is not None:
            return held[1]
        if Path(target).suffix.casefold() != ".nexus":
            return ExternalNexusQualification.refused(
                "The selected target is not a processed .nexus file."
            )
        if validate_disk:
            if capture is not None:
                try:
                    state = Path(target).stat()
                except FileNotFoundError:
                    refusal = ExternalNexusQualification.refused(
                        "The selected processed .nexus file is no longer available."
                    )
                    self._external_nexus_refusal = (capture, refusal)
                    return refusal
                except OSError:
                    refusal = ExternalNexusQualification.refused(
                        "The selected processed .nexus file could not be revalidated."
                    )
                    self._external_nexus_refusal = (capture, refusal)
                    return refusal
                snapshot = capture.target_snapshot
                if (
                    not stat.S_ISREG(state.st_mode)
                    or int(state.st_size) != snapshot.size
                    or int(state.st_mtime_ns) != snapshot.mtime_ns
                    or int(state.st_dev) != snapshot.device
                    or int(state.st_ino) != snapshot.inode
                ):
                    refusal = ExternalNexusQualification.refused(
                        "The selected processed .nexus file changed after it was "
                        "loaded; refresh Browse before opening it."
                    )
                    self._external_nexus_refusal = (capture, refusal)
                    return refusal
            else:
                try:
                    current_revision = _stable_revision(Path(target))
                except FileNotFoundError:
                    return ExternalNexusQualification.refused(
                        "The selected processed .nexus file is no longer available."
                    )
                except Exception:
                    return ExternalNexusQualification.refused(
                        "The selected processed .nexus file could not be revalidated."
                    )
                if current_revision != viewer_revision:
                    return ExternalNexusQualification.refused(
                        "The selected processed .nexus file changed after it was "
                        "opened in 2D Viewer; reload it before opening it."
                    )
        return ExternalNexusQualification.ready(target)

    def _begin_pending_reintegrate_successor(
        self,
        adoption: ReintegrateSuccessorAdoption | None = None,
    ) -> bool:
        browser = self._processed_browser
        current = browser.pending_reintegrate_successor
        if adoption is None:
            adoption = current
        if (
            type(adoption) is not ReintegrateSuccessorAdoption
            or current is not adoption
            or adoption.phase is not ReintegrateSuccessorPhase.PENDING
            or adoption.request is not None
        ):
            return False
        directive = adoption.directive
        stamp = self._operation_context_stamp()
        if (
            stamp != directive.context_stamp
            or not self._context_controller
            .reintegrate_successor_predecessor_is_current(
                directive.predecessor
            )
        ):
            browser.retire_reintegrate_successor(adoption)
            self._request_browser_catalog()
            self._notice(
                "Reintegrate published a new version, but its display owner "
                "changed; the version was cataloged without switching."
            )
            return True
        if not self._release_browse_1d_debt():
            self._ensure_timer()
            return False
        request = None
        try:
            request = (
                self._context_controller.begin_reintegrate_successor_browse(
                    directive.predecessor,
                    directive.successor_path,
                    directive.terminal_commit_identity,
                    owner=directive,
                    expected_entry=directive.entry,
                    expected_labels=directive.committed_labels,
                )
            )
            browser.begin_reintegrate_successor_load(adoption, request)
        except RuntimeError as error:
            if type(request) is BrowseLoadRequest:
                self._context_controller.cancel_reintegrate_successor_browse(
                    request
                )
            browser.retire_reintegrate_successor(adoption)
            self._request_browser_catalog()
            self._notice(
                "Reintegrate successor could not begin Browse validation: "
                f"{error}. The predecessor remains selected."
            )
            return True
        self._ensure_timer()
        return True

    def _reintegrate_successor_owner_for_poll(self) -> object | None:
        adoption = self._processed_browser.pending_reintegrate_successor
        if adoption is None:
            return None
        if adoption.phase is ReintegrateSuccessorPhase.PENDING:
            self._begin_pending_reintegrate_successor(adoption)
            adoption = self._processed_browser.pending_reintegrate_successor
            if adoption is None or adoption.request is None:
                return None
        if adoption.phase is ReintegrateSuccessorPhase.CANCELLING:
            self._retire_cancelled_reintegrate_successor(adoption)
            return None
        if adoption.phase is not ReintegrateSuccessorPhase.LOADING:
            return None
        directive = adoption.directive
        request = adoption.request
        assert request is not None
        if (
            self._operation_context_stamp() != directive.context_stamp
            or not self._context_controller
            .reintegrate_successor_predecessor_is_current(
                directive.predecessor, request,
            )
        ):
            self._cancel_reintegrate_successor_adoption(adoption)
            self._request_browser_catalog()
            self._notice(
                "Reintegrate successor was cataloged without switching "
                "because its display owner changed."
            )
            return None
        return directive

    def _settle_reintegrate_successor_browse(
        self,
        outcome: BrowseLoadOutcome,
        adoption: ReintegrateSuccessorAdoption,
    ) -> bool:
        request = adoption.request
        if (
            adoption.phase is not ReintegrateSuccessorPhase.LOADING
            or request is None
            or outcome.request is not request
        ):
            return False
        directive = adoption.directive
        self._processed_browser.retire_reintegrate_successor(adoption)
        self._request_browser_catalog()
        if outcome.status is BrowseLoadStatus.READY:
            capture = self._context_controller.capture_loaded_browse(request)
            if (
                capture is None
                or capture.target != directive.successor_path
                or capture.entry != directive.entry
                or capture.labels != directive.committed_labels
                or request.terminal_commit_identity
                is not directive.terminal_commit_identity
            ):
                raise RuntimeError(
                    "Reintegrate successor Browse lost terminal ownership"
                )
            self._notice(
                "Reintegrate successor validated; now viewing "
                f"{directive.successor_path}."
            )
            return True
        detail = outcome.detail.strip()
        suffix = f" ({detail})" if detail else ""
        self._notice(
            "Reintegrate successor was not selected; the predecessor remains "
            f"visible. Successor: {directive.successor_path}{suffix}"
        )
        return True

    def _abandon_reintegrate_successor(self) -> bool:
        adoption = self._processed_browser.pending_reintegrate_successor
        if adoption is None:
            return False
        self._cancel_reintegrate_successor_adoption(adoption)
        self._request_browser_catalog()
        return True

    def _cancel_reintegrate_successor_adoption(
        self,
        adoption: ReintegrateSuccessorAdoption,
    ) -> bool:
        browser = self._processed_browser
        if browser.pending_reintegrate_successor is not adoption:
            return False
        if adoption.phase is ReintegrateSuccessorPhase.PENDING:
            browser.retire_reintegrate_successor(adoption)
            return True
        if adoption.phase is ReintegrateSuccessorPhase.LOADING:
            adoption = browser.mark_reintegrate_successor_cancelling(adoption)
        if adoption.phase is not ReintegrateSuccessorPhase.CANCELLING:
            return False
        request = adoption.request
        assert request is not None
        self._context_controller.cancel_reintegrate_successor_browse(request)
        if not self._retire_cancelled_reintegrate_successor(adoption):
            self._ensure_timer()
        return True

    def _retire_cancelled_reintegrate_successor(
        self,
        adoption: ReintegrateSuccessorAdoption | None = None,
    ) -> bool:
        browser = self._processed_browser
        current = browser.pending_reintegrate_successor
        if adoption is None:
            adoption = current
        if (
            type(adoption) is not ReintegrateSuccessorAdoption
            or current is not adoption
            or adoption.phase is not ReintegrateSuccessorPhase.CANCELLING
            or adoption.request is None
            or self._context_controller.owns_browse_request(adoption.request)
        ):
            return False
        request = adoption.request
        if not browser.retire_reintegrate_successor(adoption):
            return False
        self._request_browser_catalog()
        deferred = self._deferred_browse_selection
        if deferred is not None and deferred.blocked_by is request:
            self._deferred_browse_selection = None
            self._select_scan(
                deferred.value,
                is_directory=deferred.is_directory,
            )
        return True

    def _retire_lost_reintegrate_successor(
        self,
        adoption: ReintegrateSuccessorAdoption | None = None,
    ) -> bool:
        """Retire a load whose controller ownership ended without an outcome."""

        browser = self._processed_browser
        current = browser.pending_reintegrate_successor
        if adoption is None:
            adoption = current
        if (
            type(adoption) is not ReintegrateSuccessorAdoption
            or current is not adoption
            or adoption.phase is not ReintegrateSuccessorPhase.LOADING
            or adoption.request is None
            or self._context_controller.owns_browse_request(adoption.request)
        ):
            return False
        request = adoption.request
        if not browser.retire_reintegrate_successor(adoption):
            return False
        self._request_browser_catalog()
        self._notice(
            "Reintegrate successor validation ended without switching; "
            "the predecessor remains selected."
        )
        deferred = self._deferred_browse_selection
        if deferred is not None and deferred.blocked_by is request:
            self._deferred_browse_selection = None
            self._select_scan(
                deferred.value,
                is_directory=deferred.is_directory,
            )
        return True

    def _abandon_reintegrate_display_owner(self) -> bool:
        changed = False
        operations = self._workspace_operations
        identity = operations.reintegrate_identity
        if identity is not None:
            changed = operations.abandon_reintegrate(identity) or changed
        return self._abandon_reintegrate_successor() or changed

    def _reintegrate_action(self, dimension) -> None:
        self._deferred_browse_reopen = None  # Reintegrate replaces a scan kept for opening
        operations = self._workspace_operations
        active = operations.reintegrate_identity
        if (
            active is not None
            and operations.current_identity is active
            and operations.reintegrate_dimension != dimension
        ):
            return
        if (
            active is not None
            and operations.current_identity is active
            and operations.reintegrate_dimension == dimension
        ):
            if operations.reintegrate_cancel_accepted:
                return
            accepted = operations.cancel_reintegrate(dimension)
            if not accepted:
                return
            notice = f"Stopping Reintegrate {dimension[0]}-D…"
            self._notice(notice)
            if (
                operations.current_identity is active
                and operations.reintegrate_identity is active
                and operations.reintegrate_cancel_accepted
            ):
                self._shell.scientific.reconcile_operation_status(notice)
            return
        if self._authored_assets.busy:
            self._notice("Reintegrate is unavailable while authored-asset confirmation is pending.")
            self._refresh_shell(); return
        if self._context_controller.browse_pending:
            self._notice(
                "Reintegrate is unavailable while Browse cleanup is pending."
            )
            self._refresh_shell(); return
        if not self._commit_focused_control_edit_for_run(): return
        snapshot = self._intents.snapshot()
        if snapshot.thaw().processing_mode == "Int 1D (XYE)":
            # XYE cannot satisfy the retained NeXus Browse cache contract.
            # Reconcile controls first so that projection diagnostics cannot
            # replace the action-specific refusal the operator just requested.
            self._refresh_shell()
            self._notice(
                f"Reintegrate {dimension[0]}-D is unavailable for XYE-only output."
            )
            return
        phase = self._lifecycle.phase; permitted = phase is RunPhase.IDLE or phase is RunPhase.FAILED and self._lifecycle.reset_permitted
        captured = self._capture_current_loaded_browse()
        if self._closing or self._closed or self._admission_state is not None or self._mutating_operation_busy() or not permitted or captured is None:
            self._notice(f"Reintegrate {dimension[0]}-D requires one stable loaded Browse context."); self._refresh_shell(); return
        try: preparation = self._reintegrate_preparation(snapshot.thaw(), dimension)
        except (TypeError, ValueError) as error: self._notice(str(error)); self._refresh_shell(); return
        stamp = self._operation_context_stamp(snapshot.revision); recaptured = self._context_controller.capture_loaded_browse(captured.request); current = self._intents.snapshot()
        try: current_preparation = self._reintegrate_preparation(current.thaw(), dimension)
        except (TypeError, ValueError): current_preparation = None
        same_browse = (
            recaptured is not None and captured.is_exactly(recaptured)
        )
        if current.revision != snapshot.revision or current_preparation != preparation or not same_browse:
            self._notice("Reintegrate context changed before dispatch."); self._refresh_shell(); return
        identity = operations.begin_reintegrate(
            captured,
            dimension=dimension,
            preparation_values=preparation,
            stamp=stamp,
        )
        if identity is None:
            self._notice(
                f"Reintegrate {dimension[0]}-D was not started; "
                "the selected artifact is unchanged."
            )
            self._refresh_shell(); return
        self._notice(
            f"Reintegrating {dimension[0]}-D into a replacement candidate…"
        ); self._refresh_shell(); self._ensure_timer()

    def _consume_reintegrate_update(
        self, update: object,
    ) -> WorkspaceRefreshEffect:
        transition = self._workspace_operations.consume_reintegrate_update(
            update
        )
        if transition.notice:
            self._notice(transition.notice)
            if update.terminal is not None:
                # Terminal ownership is already qualified by the operation
                # owner. Controls-only settlement must also retire its footer.
                self._shell.scientific.reconcile_operation_status(transition.notice)
        progress = transition.reintegrate_progress
        state = self._workspace_operations.reintegrate_state
        if (
            progress is not None
            and state is not None
            and state.identity is progress.identity
            and state.progress is progress
            and not state.cancel_accepted
            and self._workspace_operations.current_identity
            is progress.identity
        ):
            self._shell.scientific.reconcile_operation_status(
                transition.notice
            )
        if transition.reintegrate_successor is not None:
            adoption = self._processed_browser.adopt_reintegrate_successor(
                transition.reintegrate_successor
            )
            self._begin_pending_reintegrate_successor(adoption)
        if transition.request_catalog:
            self._request_browser_catalog()
        return transition.effect

    def _consume_average_update(
        self, update: object,
    ) -> WorkspaceRefreshEffect:
        transition = self._workspace_operations.consume_average_update(
            update,
            current_intent_revision=self._intents.revision,
        )
        if transition.notice:
            self._notice(transition.notice)
        if transition.average_reload is not None:
            self._processed_browser.adopt_reload(
                transition.average_reload
            )
            self._retry_pending_average_reload(report_error=True)
        if transition.request_catalog:
            self._request_browser_catalog()
        return transition.effect

    def _retry_pending_average_reload(
        self, *, report_error: bool = False,
    ) -> bool:
        browser = self._processed_browser
        directive = browser.pending_average_reload
        if directive is None:
            return False
        if self._closing or self._closed:
            browser.retire_reload(directive)
            return False
        if self._context_controller.browse_pending:
            self._ensure_timer()
            return False
        if not self._release_browse_1d_debt():
            return False
        try:
            self._context_controller.begin_browse(
                directive.target,
                terminal_commit_identity=(
                    directive.terminal_commit_identity
                ),
                source_root=directive.source_root,
            )
        except Exception as error:
            if report_error:
                self._notice(
                    "Average committed; Browse reload deferred: "
                    f"{detached_exception_strings(error)[2]}"
                )
            self._ensure_timer()
            return False
        self._processed_browser.retire_terminal(force=True)
        return browser.retire_reload(directive)

    def _average_action(self, snapshot: RunIntentSnapshot) -> None:
        if self._authored_assets.busy:
            self._notice("Average is unavailable while authored-asset confirmation is pending.")
            self._refresh_shell(); return
        operations = self._workspace_operations
        intent = snapshot.thaw()
        if getattr(intent.background, "mode", "None") != "None":
            self._notice(
                "Average Scan does not support an active Background; "
                "choose Background: None before averaging."
            )
            self._refresh_shell()
            return
        source = intent.source_spec
        phase = self._lifecycle.phase
        if (self._closing or self._closed or self._admission_state is not None or self._mutating_operation_busy()
                or phase not in {RunPhase.IDLE, RunPhase.FAILED}
                or phase is RunPhase.FAILED and not self._lifecycle.reset_permitted
                or type(source) is not SourceSpec or not intent.save_path
                or intent.output_mode != "Overwrite" or intent.live_mode
                or intent.processing_mode == "Int 1D (XYE)"
                or tool_from_mode_text(intent.processing_mode)
                not in {Tool.INT_1D, Tool.INT_2D}):
            self._notice("Average requires one finite image source, Overwrite NeXus output, non-Live execution, an integration mode, and an idle workspace."); self._refresh_shell(); return
        self._refresh_poni_fact(snapshot)
        if not self._poni_ready:
            # its own notice, in the Run gate's words (P2 terminal-review N1: it came back with none)
            self._notice("Average needs a PONI calibration." if not intent.poni_file else
                         "Average needs a readable, parseable PONI calibration.")
            self._refresh_shell()
            return
        try:
            from pathlib import Path
            from .output_preflight import _resolved_generated_target
            options = source.options
            syntactic_name = options.get("scan_name")
            if syntactic_name is not None and (
                type(syntactic_name) is not str or not syntactic_name
            ):
                raise ValueError("Average source scan name is invalid.")
            name = syntactic_name or Path(str(
                options.get("selected_file") or source.uri
            )).stem
            if not name:
                raise ValueError("Average source scan name is empty.")
            generated = _resolved_generated_target(
                project_output_request(intent.save_path, intent.project_root), name,
                grazing_incidence=bool(intent.gi.enabled),
            )
            target = os.path.abspath(os.path.expanduser(str(generated)))
        except (TypeError, ValueError, OverflowError) as error:
            self._notice(str(error)); self._refresh_shell(); return
        observation = self._source_selection.observation
        choices = (
            observation.gi_motor_choices
            if observation is not None
            and observation.intent_revision == snapshot.revision
            and observation.source == source
            else None
        )
        try:
            frozen = self._intents.freeze(
                expected_revision=snapshot.revision,
                gi_motor_choices=choices,
            )
        except (TypeError, ValueError) as error:
            self._notice(str(error)); self._refresh_shell(); return
        except Exception as error:
            self._error_notice("Average configuration freeze failed", error)
            return
        if type(frozen) is IntentRecaptureRequired:
            self._notice("Average context changed before dispatch.")
            self._refresh_shell()
            return
        if (
            type(frozen) is not IntentFreezeAccepted
            or frozen.revision != snapshot.revision
            or type(frozen.configuration) is not FrozenRunConfiguration
        ):
            self._notice("Average configuration freeze returned invalid state.")
            self._refresh_shell()
            return
        identity = operations.begin_average(
            frozen.configuration,
            target,
            revision=snapshot.revision,
        )
        if identity is None:
            self._notice("Average operation was not started."); self._refresh_shell(); return
        self._notice("Averaging the finite source…"); self._refresh_shell(); self._ensure_timer()

    @property
    def _admission(self) -> AdmissionToken | None:
        state = self._admission_state
        return None if state is None else state.token

    @_admission.setter
    def _admission(self, token: AdmissionToken | None) -> None:
        self._admission_state = (
            None if token is None else _AdmissionPageOwner(token)
        )

    def select_source(self, source: SourceSelection) -> None:
        if self._closing or self._closed:
            return
        self._apply_source_observation_transition(
            self._source_selection.select(source)
        )

    def close_workspace(self) -> StartClosed:
        terminal = self._terminal_close
        if terminal is not None:
            return terminal

        first = not self._closing
        if first:
            self._closing = True
            self._pending_viewer_2d_path = None
            self._deferred_browse_selection = None
            self._deferred_browse_reopen = None
            self._abandon_reintegrate_display_owner()
            self._retire_native_plot_axis_transition()
            self._retire_batch_presentation(force=True)
            self._apply_authored_asset_transition(
                self._authored_assets.begin_close()
            )
            self._metadata_operations.begin_close()
            self._processed_browser.retire_terminal(force=True)
            for dialog in (self._metadata_dialog, self._metadata_plot_dialog, self._scan_roi_dialog,
                           self._peak_dialog, self._phase_dialog, self._metadata_question_dialog):
                if dialog is not None: dialog.close()
            ScatteringWorkspace._clear_presentation_targets(self)
            if hasattr(self, "_background_owner"):
                self._release_display_background()  # the page closing lets its display background go
            self._browse_1d_detached = None
            self._source_selection.begin_close()
            self._shell.browser.cancel_pending_frame_selection()
            self._run_timer.stop()
            self._browser_catalog_timer.stop()
            self._processed_browser.begin_close()
            self._close_identity = (
                self._context_controller.run_identity
                or self._lifecycle.active_run_identity
                or self._lifecycle.attempt_run_identity
            )

        catalog_clean = self._processed_browser.retry_close()

        operations = getattr(self, "_workspace_operations", None)
        analysis_slot = getattr(self, "_analysis_slot", None)
        try:
            authored_cleanup_identity = self._authored_assets.cleanup_identity
            operation_identity_before_close = (
                None
                if (
                    operations is None
                    or type(authored_cleanup_identity)
                    is not OperationIdentity
                )
                else operations.current_identity
            )
            operation_close = (
                None if operations is None else operations.close()
            )
            operation_clean = (
                operations is None
                or operation_close.cleanup_status is CleanupStatus.CLEANED
            )
            if operation_close is not None:
                anonymous_clean_retirement = (
                    type(authored_cleanup_identity) is OperationIdentity
                    and operation_identity_before_close
                    is authored_cleanup_identity
                    and operation_close.cleanup_status
                    is CleanupStatus.CLEANED
                    and operation_close.identity is None
                    and not operations.owned
                    and operations.current_identity is None
                )
                self._apply_authored_asset_transition(
                    self._authored_assets.operation_lost(
                        authored_cleanup_identity
                    )
                    if anonymous_clean_retirement
                    else self._authored_assets.consume_close_receipt(
                        operation_close
                    )
                )
            operation_clean = (
                operation_clean
                and self._authored_assets.lifecycle
                is AuthoredAssetOwnerLifecycle.CLOSED
            )
        except Exception:
            operation_clean = False

        try:
            metadata_cleanup_identity = (
                self._metadata_operations.cleanup_identity
            )
            analysis_identity_before_close = (
                None
                if analysis_slot is None
                else analysis_slot.current_identity
            )
            analysis_close = (
                None if analysis_slot is None else analysis_slot.close()
            )
            analysis_clean = (
                analysis_slot is None
                or analysis_close.cleanup_status is CleanupStatus.CLEANED
            )
            if (
                analysis_close is not None
                and metadata_cleanup_identity is not None
            ):
                anonymous_clean_retirement = (
                    analysis_identity_before_close
                    is metadata_cleanup_identity
                    and analysis_close.cleanup_status
                    is CleanupStatus.CLEANED
                    and analysis_close.identity is None
                    and not analysis_slot.owned
                    and analysis_slot.current_identity is None
                )
                if anonymous_clean_retirement:
                    self._metadata_operations.lost(
                        metadata_cleanup_identity
                    )
                else:
                    self._metadata_operations.consume_close_receipt(
                        analysis_close
                    )
            analysis_clean = (
                analysis_clean
                and self._metadata_operations.lifecycle
                is MetadataLifecycle.CLOSED
            )
            if analysis_clean:
                self._analysis_identity = None
                self._analysis_kind = None
                self._analysis_target = None
                self._analysis_generation = None
                self._analysis_anchor = None
                self._analysis_request = None
                self._analysis_fingerprint = ""
        except Exception:
            analysis_clean = False

        from xdart.gui.pages.values import PageCleanup
        phase_close = self._shell.scientific.shutdown_phase_overlays()
        # each fit window's host, open or retired, drains its worker first (NEXT-128-WINDOW-POLISH item 11)
        fit_closes = tuple(host.shutdown() for host in (*(getattr(self, "_fit_hosts", None) or {}).values(),
                                                        *(getattr(self, "_retired_fit_hosts", None) or ())))
        if (phase_close.status is not PageCleanup.CLEAN
                or any(receipt.status is not PageCleanup.CLEAN for receipt in fit_closes)
                or not self._release_browse_1d_debt()
                or not self._clear_viewer_1d_renderer(close=True)
                or not self._clear_viewer_2d_renderer(close=True)
                or not self._shell.scientific.clear_workspace()):
            return StartClosed(
                LifecycleResult(
                    LifecycleStatus.REJECTED,
                    self._lifecycle.phase,
                    run_identity=self._close_identity,
                ),
                (),
                CleanupStatus.CLEANUP_PENDING,
                cleanup_identity=self._close_identity,
            )
        token = self._admission
        if token is not None and self._run_executor is not None:
            self._release_admission(token)
            self._refuse_preparing(token)
        admission_clean = self._admission is None

        browse = self._context_controller.close()
        base = self._close_base
        refresh_base = (
            base is None
            or base.lifecycle_result.status is LifecycleStatus.REJECTED
        )
        base_released_executor = False
        if refresh_base:
            if self._pipeline is None:
                result = self._lifecycle.close()
                base = StartClosed(result)
            elif base is None:
                base = self._pipeline.close()
                base_released_executor = True
            else:
                base = self._pipeline.retry_close_lifecycle(
                    self._close_identity
                )
            self._close_base = base
            if self._close_identity is None:
                self._close_identity = base.cleanup_identity
            recovery_failures = self._close_recovery_failures
            self._close_recovery_failures = recovery_failures + tuple(
                failure
                for failure in base.recovery_failures
                if failure not in recovery_failures
            )
            if any(
                failure.operation == "source.cancel"
                for failure in base.recovery_failures
            ):
                self._close_source_pending = True

        if (
            not first
            and self._close_source_pending
            and self._pipeline is not None
        ):
            source_status, source_failures = (
                self._pipeline.retry_close_source()
            )
            if source_failures:
                recovery_failures = self._close_recovery_failures
                self._close_recovery_failures = (
                    recovery_failures
                    + tuple(
                        failure
                        for failure in source_failures
                        if failure not in recovery_failures
                    )
                )
            if source_status is CleanupStatus.CLEANED:
                self._close_source_pending = False

        identity = self._close_identity
        executor_receipt = self._close_executor
        if (
            base_released_executor
            and identity is not None
            and base.cleanup_identity is identity
        ):
            executor_receipt = ExecutorClosed(
                identity,
                base.cleanup_status,
                base.primary,
                base.cleanup_failures,
                quarantined=base.quarantined,
            )
        elif identity is not None and (
            executor_receipt is None
            or executor_receipt.cleanup_status
            is not CleanupStatus.CLEANED
        ):
            if self._run_executor is not None:
                try:
                    candidate = self._run_executor.close(identity)
                except Exception:
                    candidate = None
                if executor_closed_is_valid(candidate, identity):
                    executor_receipt = candidate
        self._close_executor = executor_receipt

        executor_clean = (
            identity is None
            or (
                executor_receipt is not None
                and (
                    executor_receipt.cleanup_status is CleanupStatus.CLEANED
                    or executor_receipt.quarantined
                )
            )
        )
        components_clean = (
            admission_clean
            and operation_clean
            and analysis_clean
            and catalog_clean
            and browse.cleanup_status is CleanupStatus.CLEANED
            and executor_clean
            and not self._close_source_pending
            and all(
                failure.operation
                in {
                    "lifecycle.close",
                    "executor.close",
                    "source.cancel",
                }
                for failure in self._close_recovery_failures
            )
        )
        lifecycle_result = base.lifecycle_result
        if (
            components_clean
            and identity is not None
            and lifecycle_result.phase is RunPhase.STOPPING
            and self._pipeline is not None
        ):
            lifecycle_result = self._pipeline.owners_closed(
                OwnersClosed(identity)
            )
        all_clean = (
            components_clean
            and lifecycle_result.status
            in {LifecycleStatus.APPLIED, LifecycleStatus.SUPERSEDED}
            and lifecycle_result.phase is RunPhase.CLOSED
        )

        cleanup_failures = tuple(base.cleanup_failures)
        primary = base.primary
        if executor_receipt is not None:
            cleanup_failures += tuple(
                failure
                for failure in executor_receipt.cleanup_failures
                if failure not in cleanup_failures
            )
            if primary is None:
                primary = executor_receipt.primary
        cleanup_failures += tuple(
            failure
            for failure in browse.cleanup_failures
            if failure not in cleanup_failures
        )
        receipt = StartClosed(
            lifecycle_result,
            self._close_recovery_failures,
            (
                CleanupStatus.CLEANED
                if all_clean and not (
                    executor_receipt is not None and executor_receipt.quarantined
                )
                else CleanupStatus.CLEANUP_PENDING
            ),
            primary,
            cleanup_failures,
            identity,
            quarantined=all_clean and executor_receipt is not None and executor_receipt.quarantined,
        )
        if not all_clean:
            return receipt

        self._context_controller.release_acquisition(identity)
        self._finalize_close()
        self._terminal_close = receipt
        return receipt

    def _finalize_close(self) -> None:
        if self._closed:
            return
        for signal, slot in self._connections:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._connections.clear()
        self._source_selection.finalize_close()
        self._processed_browser.retry_close()
        self._external_nexus_refusal = None
        self._source_status.close()
        self._closed = True

    def _handle_shell_command(self, command: object) -> None:
        ScatteringWorkspace._observe_operation_stamp(self)
        if (
            self._closing
            or self._closed
            or type(command) is not ShellCommand
        ):
            return
        kind = command.kind
        if kind is ShellCommandKind.LAUNCH_EXTERNAL_VIEWER:
            tool = external_tool_id(command.value)
            if tool is None:
                return
            nexus = (
                self._qualify_external_nexus(
                    validate_disk=True,
                    browsed=command.artifacts[0] if command.artifacts else None,
                )
                if tool is ExternalToolId.NEXPY_SELECTED
                else None
            )
            receipt = self._external_tools.launch(
                tool, nexus=nexus,
            )
            self._notice(receipt.diagnostic)
            if command.artifacts and receipt.status is not ExternalToolLaunchStatus.ACCEPTED:
                self._shell.browser.show_refusal("NeXpy did not open", receipt.diagnostic)
            self._shell.tools.reconcile_external_tool(
                self._external_tools.availability(
                    tool, nexus=nexus,
                )
            )
            return
        if kind in {ShellCommandKind.SHOW_METADATA, ShellCommandKind.LAUNCH_TOOL,
                    ShellCommandKind.ANALYSIS_ACTION}:
            from .analysis_mount import mount_target
            target = mount_target(kind, command.value)
            if target is not None:
                self._open_analysis_mount(
                    target, focus_roi=str(command.value) in {"roi_statistics", "roi_stats"})
                return
        analysis_locked = (
            kind in {
                ShellCommandKind.RUN_ACTION,
                ShellCommandKind.SET_BACKGROUND,
            }
            or kind is ShellCommandKind.CONTROL_ACTION
            and command.value in {
                "calibrate",
                "make_mask",
                "reintegrate_1d",
                "reintegrate_2d",
            }
        )
        if self._analysis_operation_busy() and analysis_locked:
            self._notice("Analysis operation is still active.")
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )
            return
        operation_cancel = (
            kind is ShellCommandKind.SET_BACKGROUND
            and self._background_identity is not None
            and self._workspace_operations.current_identity
            is self._background_identity
            or kind is ShellCommandKind.CONTROL_ACTION
            and (
                command.value == "calibrate"
                and self._authored_assets.asset == "poni"
                and self._authored_assets.phase is AuthoredAssetPhase.RUNNING
                and self._authored_assets.operation_identity is not None
                and self._workspace_operations.current_identity
                is self._authored_assets.operation_identity
                or command.value == "make_mask"
                and self._authored_assets.asset == "mask"
                and self._authored_assets.phase is AuthoredAssetPhase.RUNNING
                and self._authored_assets.operation_identity is not None
                and self._workspace_operations.current_identity
                is self._authored_assets.operation_identity
                or command.value == f"reintegrate_{self._workspace_operations.reintegrate_dimension}"
                and self._workspace_operations.reintegrate_identity is not None
                and self._workspace_operations.current_identity
                is self._workspace_operations.reintegrate_identity
            )
        )
        operation_locked = kind in {ShellCommandKind.RUN_ACTION, ShellCommandKind.SET_BACKGROUND, ShellCommandKind.CONTROL_DRAFT, ShellCommandKind.CONTROL_EDIT, ShellCommandKind.CONTROL_BROWSE, ShellCommandKind.CONTROL_ACTION, ShellCommandKind.SET_PROCESSING_MODE, ShellCommandKind.SET_BATCH, ShellCommandKind.SET_CORES, ShellCommandKind.SET_LIVE, ShellCommandKind.SET_OUTPUT_POLICY} or kind is ShellCommandKind.MENU and (command.value == "Config:Performance Diagnostics…" or str(command.value).startswith("Config:Heavy residency:"))
        operation_retry = (
            kind is ShellCommandKind.RUN_ACTION
            and self._workspace_operations.average_pending is not None
            and self._workspace_operations.current_identity
            is self._workspace_operations.average_identity
        )
        if (
            self._experiment_operation_busy()
            and operation_locked
            and not operation_cancel
            and not operation_retry
        ):
            self._notice("Experiment operation is still active.")
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )
            return
        if kind is ShellCommandKind.RUN_ACTION:
            self._run_action()
            return
        if kind is ShellCommandKind.PAGE_TOOL and command.value == "export-run":
            self._workflow_export_actions.choose()
            return
        if kind is ShellCommandKind.STOP:
            average = self._workspace_operations.average_identity
            if average is not None and self._workspace_operations.current_identity is average:
                accepted = self._workspace_operations.cancel_average()
                self._notice("Cancelling Average…" if accepted else "Average cancellation was not accepted.")
                self._refresh_shell(); return
            self._stop_run()
            return
        if kind is ShellCommandKind.MENU:
            if command.value == "Config:Save":
                self._save_run_intent_profile()
                return
            if command.value == "Config:Load":
                self._load_run_intent_profile()
                return
            if command.value == "Config:Performance Diagnostics…":
                self._edit_performance_diagnostics()
                return
            if command.value == "Help:Export Analyze Results Notebook":
                self._export_results_notebook()
                return
            prefix = "Config:Heavy residency:"
            if str(command.value).startswith(prefix):
                label = str(command.value)[len(prefix):]
                values = {"Auto": None, "16": 16, "32": 32, "64": 64}
                if label not in values:
                    return
                snapshot = self._intents.snapshot()
                candidate = snapshot.thaw()
                value = values[label]
                if value is None:
                    candidate.run_options.pop("heavy_window", None)
                else:
                    candidate.run_options["heavy_window"] = value
                result = self._intents.commit(
                    candidate, expected_revision=snapshot.revision,
                )
                if isinstance(result, IntentRecaptureRequired):
                    self._notice("Heavy residency edit superseded; review current value.")
                else:
                    active = any(value is not None for value in (
                        self._lifecycle.active_run_identity,
                        self._lifecycle.attempt_run_identity,
                    ))
                    self._notice(
                        f"Heavy residency {label} selected"
                        + (" for the next run." if active else ".")
                    )
                self._refresh_shell()
                return
            if command.value == "File:Open Folder":
                self._choose_browser_directory()
            return
        if kind is ShellCommandKind.REFRESH_BROWSER:
            self._deferred_browse_selection = None
            deferred = self._deferred_browse_reopen
            self._deferred_browse_reopen = None
            if deferred is not None and self._notice_text == _browse_reopen_notice(deferred.value):
                self._notice("")
            self._abandon_reintegrate_display_owner()
            self._processed_browser.clear_directory_cache()
            self._request_browser_catalog()
            return
        if kind is ShellCommandKind.SHOW_ALL:
            if ScatteringWorkspace._select_every_frame(self):
                self._refresh_shell()
            return
        if kind is ShellCommandKind.SELECT_SCAN:
            value = command.value
            if command.path == ("directory",):
                self._select_scan(value, is_directory=True)
                return
            if command.path == ("artifact", "recheck"):
                ScatteringWorkspace._recheck_scan(self, value)
                return
            self._retain_outgoing_display = False
            # a display background follows into another scan or file (his pick "Any scan or file")
            ScatteringWorkspace._clear_presentation_targets(self)
            if command.path not in {(), ("artifact",)}:
                return
            mode = self._intents.snapshot().thaw().processing_mode
            tool = tool_from_mode_text(mode)
            if (type(value) is str and value and (
                    tool is Tool.XYE_VIEWER
                    or mode == "Int 1D (XYE)" and value.lower().endswith(".xye"))):
                selected = command.artifacts or (value,)
                current_path = value
                if command.intent is not FrameSelectionIntent.EXACT:
                    current, prior = self._context_controller.viewer_1d_artifact_selection
                    if command.intent is FrameSelectionIntent.TOGGLE_TRACE:
                        selected = tuple(
                            path for path in prior if path not in selected
                        ) + tuple(
                            path for path in selected if path not in prior
                        )
                    elif command.intent is FrameSelectionIntent.REMOVE_TRACE_RANGE:
                        selected = tuple(
                            path for path in prior if path not in selected
                        )
                    else:
                        selected = tuple(dict.fromkeys((*prior, *selected)))
                    if not selected:
                        return
                    current_path = (
                        value if value in selected else current
                        if current in selected else selected[-1]
                    )
                self._open_viewer_1d_paths(selected, current_path=current_path)
                return
            if tool is Tool.IMAGE_VIEWER and type(value) is str and value:
                self._open_viewer_2d_path(value)
                return
            if (getattr(self._context_controller, "viewer_1d_owned", False)
                    and not self._clear_viewer_1d_renderer(close=True)):
                return
            if self._context_controller.viewer_2d_owned:
                if not self._clear_viewer_2d_renderer(close=True):
                    return
            self._select_scan(value, is_directory=False)
            return
        if kind in {
            ShellCommandKind.SELECT_FRAME,
            ShellCommandKind.HYDRATE_FRAME,
            ShellCommandKind.SELECT_BROWSER_FRAMES,
        }:
            self._retire_batch_presentation()
            self._retain_outgoing_display = False
            selection = self._context_controller.selection
            if (
                selection is None
                or selection.kind is not ContextKind.VIEWER_1D
            ):
                # a display background follows the frames selected (LIVE-1218-VIEWER2D-BG)
                ScatteringWorkspace._clear_presentation_targets(self)
            if kind is not ShellCommandKind.SELECT_BROWSER_FRAMES:
                self._shell.browser.cancel_pending_frame_selection()
            self._select_frames(command)
            return
        if kind is ShellCommandKind.CONTROL_DRAFT:
            self._on_field_draft(command.path, command.value)
            return
        if kind is ShellCommandKind.CONTROL_EDIT:
            self._on_field_value(command.path, command.value)
            return
        if kind is ShellCommandKind.CONTROL_BROWSE:
            self._choose_control_path(command.path)
            return
        if kind is ShellCommandKind.CONTROL_ACTION:
            if command.value == "calibrate": self._calibrate_action(); return
            if command.value == "make_mask": self._mask_action(); return
            if command.value in {"reintegrate_1d", "reintegrate_2d"}: self._reintegrate_action(command.value[-2:]); return
            if command.value == "advanced_processing":
                self._edit_advanced_settings()
                return
            labels = {
                "reintegrate_1d": "Reintegrate 1D",
                "reintegrate_2d": "Reintegrate 2D",
                "calibrate": "Calibration",
                "make_mask": "Mask creation",
                "refine_geometry": "Geometry refinement",
            }
            label = labels.get(str(command.value), "Control action")
            self._notice(
                f"{label} is unavailable: no vNext operation service is "
                "mounted."
            )
            return
        if kind is ShellCommandKind.ANALYSIS_ACTION:
            self._notice(
                "Analysis action is unavailable: no vNext analysis service "
                "is mounted."
            )
            return
        if kind is ShellCommandKind.SET_BACKGROUND:
            self._background_action()
            return
        if kind in {
            ShellCommandKind.SET_PROCESSING_MODE,
            ShellCommandKind.SET_BATCH,
            ShellCommandKind.SET_CORES,
            ShellCommandKind.SET_LIVE,
            ShellCommandKind.SET_OUTPUT_POLICY,
        }:
            self._edit_run_strip(kind, command.value)
            return
        if self._edit_scientific_preference(command):
            self._refresh_shell()

    def _run_action(self) -> None:
        operations = self._workspace_operations
        pending = operations.average_pending
        average = operations.average_identity
        if (
            pending is not None
            and average is not None
            and operations.current_identity is average
        ):
            accepted = operations.retry_average()
            self._notice(
                "Retrying Average cleanup…"
                if accepted
                else "Average cleanup retry was not accepted."
            )
            self._refresh_shell()
            if accepted:
                self._ensure_timer()
            return
        phase = self._lifecycle.phase
        if phase is RunPhase.RUNNING:
            ScatteringWorkspace._flush_presentation_target(self)
            try:
                result = self._context_controller.pause()
            except Exception as error:
                self._error_notice("Pause failed", error)
            else:
                diagnostic = getattr(result, "diagnostic", None)
                self._notice(
                    "" if diagnostic is None else diagnostic.message
                )
                self._refresh_shell()
            return
        if phase is RunPhase.PAUSED:
            ScatteringWorkspace._clear_presentation_targets(self)
            try:
                result = self._context_controller.resume()
            except Exception as error:
                self._error_notice("Resume failed", error)
            else:
                diagnostic = getattr(result, "diagnostic", None)
                self._notice(
                    "" if diagnostic is None else diagnostic.message
                )
                self._refresh_shell()
                self._ensure_timer()
            return
        snapshot = self._intents.snapshot()
        intent = snapshot.thaw()
        tool = tool_from_mode_text(intent.processing_mode)
        if tool in {Tool.STITCH, Tool.RSM}:
            self.toolRequested.emit("stitch" if tool is Tool.STITCH else "rsm")
            return
        stored_average = intent.run_options.get(
            "series_average", False
        )
        if type(stored_average) is not bool:
            self._notice("Average Scan must be stored as true or false.")
            self._refresh_shell()
            return
        if (
            stored_average
            and intent.processing_mode != "Int 1D (XYE)"
            and tool in {Tool.INT_1D, Tool.INT_2D}
        ):
            if not self._commit_focused_control_edit_for_run():
                return
            snapshot = self._intents.snapshot()
            intent = snapshot.thaw()
            tool = tool_from_mode_text(intent.processing_mode)
            stored_average = intent.run_options.get(
                "series_average", False
            )
            if type(stored_average) is not bool:
                self._notice("Average Scan must be stored as true or false.")
                self._refresh_shell()
                return
            if (
                stored_average
                and intent.processing_mode != "Int 1D (XYE)"
                and tool in {Tool.INT_1D, Tool.INT_2D}
            ):
                self._average_action(snapshot)
                return
        if tool is Tool.XYE_VIEWER:
            self._choose_viewer_1d_files()
            return
        if tool is Tool.IMAGE_VIEWER:
            if intent.live_mode and self._context_controller.run_identity is None:
                self._notice("2D Viewer Live requires a retained acquisition session")
                return
            self._choose_viewer_2d_file(
                reload=self._context_controller.viewer_2d_context is not None)
            return
        if (self._context_controller.viewer_2d_owned
                and not self._clear_viewer_2d_renderer(close=True)):
            self._notice("2D Viewer cleanup remains pending")
            return
        if (getattr(self._context_controller, "viewer_1d_owned", False)
                and not self._clear_viewer_1d_renderer(close=True)):
            self._notice("1D Viewer cleanup remains pending")
            return
        if not self._commit_focused_control_edit_for_run():
            return
        snapshot = self._intents.snapshot()
        average = snapshot.thaw().run_options.get("series_average", False)
        if type(average) is not bool:
            self._notice("Average Scan must be stored as true or false.")
            self._refresh_shell()
            return
        if (
            average
            and snapshot.thaw().processing_mode != "Int 1D (XYE)"
            and tool_from_mode_text(snapshot.thaw().processing_mode)
            in {Tool.INT_1D, Tool.INT_2D}
        ):
            self._average_action(snapshot)
            return
        self.point_images.finish_run(reset_brake=True)
        self._begin_run()

    def _commit_focused_control_edit_for_run(self) -> bool:
        """Commit the one active editor before capturing the next run.

        The focused editor is the sole presentation value that can be newer
        than the revisioned intent when an action arrives before
        ``editingFinished``; the renderer never owns a second form snapshot.
        """

        try:
            edit = self._shell.controls.focused_form_edit()
        except Exception as error:
            self._error_notice("Run edit capture failed", error)
            return False
        if edit is None:
            return True
        if self._source_selection.owns_edit(edit.path):
            try:
                transition = self._source_selection.edit(
                    edit.path,
                    edit.value,
                )
            except Exception as error:
                self._error_notice("Run edit commit failed", error)
                return False
            receipt = transition.intent
            if (
                receipt is not None
                and type(receipt.result) is IntentRecaptureRequired
            ):
                transition = replace(
                    transition,
                    notice=(
                        "Run not started: edit superseded; review current "
                        "value."
                    ),
                )
            self._apply_source_observation_transition(transition)
            return bool(
                transition.notice == ""
                and (
                    receipt is None
                    or type(receipt.result) is IntentCommitAccepted
                )
            )
        snapshot = self._intents.snapshot()
        reduced = reduce_control_edit(
            snapshot,
            edit.path,
            edit.value,
            observation=self._source_selection.project_observation(snapshot),
        )
        if isinstance(reduced, EditRefusal):
            self._notice(reduced.reason)
            self._refresh_shell()
            return False
        if isinstance(reduced, EditNoChange):
            self._notice("")
            return True
        try:
            result = self._intents.commit(
                reduced, expected_revision=snapshot.revision
            )
        except Exception as error:
            self._error_notice("Run edit commit failed", error)
            return False
        if type(result) is IntentCommitAccepted:
            self._notice("")
            self._reconcile_snapshot(snapshot, result.snapshot)
            return True
        if type(result) is IntentRecaptureRequired:
            self._notice(
                "Run not started: edit superseded; review current value."
            )
            self._reconcile_snapshot(snapshot, result.snapshot)
        return False

    def _profile_action_permitted(self) -> bool:
        phase = self._lifecycle.phase
        return (
            not self._closing
            and not self._closed
            and self._admission_state is None
            and not self._experiment_operation_busy()
            and (
                phase is RunPhase.IDLE
                or phase is RunPhase.FAILED
                and self._lifecycle.reset_permitted
            )
        )

    def _choose_profile_path_dialog(
        self,
        action: str,
        start_directory: str,
    ) -> str | None:
        file_filter = "XDART profiles (*.json);;All files (*)"
        if action == "save":
            selected = next(iter(file_dialogs.ask(
                self, "Save scattering profile", start=start_directory, save=True, file_filter=file_filter,
            )), "")
        elif action == "load":
            selected = next(iter(file_dialogs.ask(
                self, "Load scattering profile", start=start_directory, file_filter=file_filter,
            )), "")
        else:  # pragma: no cover - private callers are closed above
            raise ValueError("profile action must be 'save' or 'load'")
        return selected or None

    def _choose_results_notebook_dialog(self, start_directory: str) -> str | None:
        selected = next(iter(file_dialogs.ask(
            self, "Export Analyze Results Notebook", start=start_directory, save=True,
            file_filter="Jupyter notebooks (*.ipynb);;All files (*)",
        )), "")
        return selected or None

    def _selected_results_notebook_sources(
        self,
    ) -> tuple[str, tuple[str, ...], str]:
        nexus = self._qualify_external_nexus(validate_disk=True)
        if nexus.target is not None:
            return "nexus", (nexus.target,), ""
        if self._closing or self._closed:
            return "", (), "The workspace is closing; results are unavailable."
        if self._workspace_operations.busy:
            return "", (), "A workspace operation is active; wait for it to finish."
        if self._lifecycle.phase not in {RunPhase.IDLE, RunPhase.FAILED}:
            return "", (), "An acquisition writer is active; wait for it to finish."
        controller = self._context_controller
        context = controller.viewer_1d_context
        selection = controller.selection
        navigation = controller.navigation
        if (
            type(context) is not Viewer1DContext
            or context.state is not Viewer1DState.READY
            or selection is None
            or selection.kind is not ContextKind.VIEWER_1D
            or not selection.names(context)
            or len(navigation.frames) != len(context.paths)
            or not navigation.selected
        ):
            return "", (), nexus.reason
        selected_paths = []
        for frame in navigation.selected:
            try:
                index = next(
                    index for index, candidate in enumerate(navigation.frames)
                    if candidate is frame
                )
                path = context.paths[index]
                state = Path(path).stat()
            except (StopIteration, OSError):
                return "", (), "A selected XYE result is no longer available."
            if (
                not os.path.isabs(path)
                or Path(path).suffix.casefold() != ".xye"
                or not stat.S_ISREG(state.st_mode)
            ):
                return "", (), "Select ready XYE result files or one stable processed NeXus file."
            selected_paths.append(path)
        return "xye", tuple(selected_paths), ""

    def _capture_workflow_recipe(self):
        """Capture the committed intent through its public profile codec without allocating a run generation."""
        import json
        from xrd_tools.notebooks.workflow import WorkflowRecipe
        if not self._profile_action_permitted():
            raise ValueError("WORKFLOW_IDLE_REQUIRED: wait for the current operation to finish")
        if not self._commit_focused_control_edit_for_run():
            raise ValueError("WORKFLOW_SETTINGS_REQUIRED: finish the current control edit")
        return WorkflowRecipe("int", json.loads(dump_run_intent_profile(self._intents.snapshot().thaw())))

    def _export_results_notebook(self) -> None:
        kind, paths, reason = self._selected_results_notebook_sources()
        if not paths:
            self._notice(reason)
            return
        try:
            selected = self._results_notebook_chooser(str(Path(paths[0]).parent))
        except Exception as error:
            self._error_notice("Results notebook chooser failed", error)
            return
        if type(selected) is not str or not selected:
            return
        destination = Path(selected).expanduser()
        if destination.suffix.casefold() != ".ipynb":
            destination = destination.with_name(f"{destination.name}.ipynb")
        try:
            self._write_profile_atomically(
                destination, results_notebook_text(kind=kind, paths=paths),
            )
        except Exception as error:
            self._error_notice("Results notebook export failed", error)
            return
        remember_browse_path(destination)
        self._notice(f"Results notebook saved: {destination.name}")

    def _choose_run_intent_profile_path(self, action: str) -> Path | None:
        intent = self._intents.snapshot().thaw()
        start_directory = browse_start_dir(
            "",
            fallback=intent.project_root,
        )
        try:
            selected = self._profile_path_chooser(action, start_directory)
        except Exception as error:
            self._error_notice("Profile chooser failed", error)
            return None
        if type(selected) is not str or not selected:
            return None
        path = Path(selected).expanduser()
        if action == "save" and not path.suffix:
            path = path.with_suffix(".json")
        return path

    @staticmethod
    def _write_profile_atomically(path: Path, text: str) -> None:
        from xrd_tools.io.export import write_exports_atomically
        write_exports_atomically(((path, text),))

    def _save_run_intent_profile(self) -> None:
        if not self._profile_action_permitted():
            self._notice("Profiles can be saved only while the workspace is idle.")
            self._refresh_shell()
            return
        if not self._commit_focused_control_edit_for_run():
            return
        path = self._choose_run_intent_profile_path("save")
        if path is None:
            return
        if not self._profile_action_permitted():
            self._notice("Profile save cancelled because the workspace became active.")
            self._refresh_shell()
            return
        try:
            text = dump_run_intent_profile(
                self._intents.snapshot().thaw()
            )
            self._write_profile_atomically(path, text)
        except Exception as error:
            self._error_notice("Profile save failed", error)
            return
        remember_browse_path(path)
        self._notice(f"Profile saved: {path.name}")
        self._refresh_shell()

    def _load_run_intent_profile(self) -> None:
        if not self._profile_action_permitted():
            self._notice("Profiles can be loaded only while the workspace is idle.")
            self._refresh_shell()
            return
        path = self._choose_run_intent_profile_path("load")
        if path is None:
            return
        if not self._profile_action_permitted():
            self._notice("Profile load cancelled because the workspace became active.")
            self._refresh_shell()
            return
        prior = self._intents.snapshot()
        try:
            candidate = load_run_intent_profile(
                path.read_text(encoding="utf-8")
            )
            if candidate.processing_mode == "Int 1D (XYE)":
                _drop_nexus_only_performance_options(candidate)
        except Exception as error:
            self._error_notice("Profile load failed", error)
            return
        if not self._profile_action_permitted():
            self._notice("Profile load cancelled because the workspace became active.")
            self._refresh_shell()
            return
        try:
            result = self._intents.commit(
                candidate,
                expected_revision=prior.revision,
            )
        except Exception as error:
            self._error_notice("Profile load commit failed", error)
            return
        if type(result) is IntentCommitAccepted:
            remember_browse_path(path)
            self._notice(f"Profile loaded: {path.name}")
        else:
            self._notice("Profile load superseded; review current values.")
        self._reconcile_snapshot(prior, result.snapshot)

    def _begin_run(self) -> None:
        self._deferred_browse_reopen = None  # a Run replaces a scan kept for opening
        self.point_images.finish_run()
        pipeline = self._pipeline
        if self._closing or self._closed or pipeline is None:
            self._notice("Standard execution is unavailable.")
            return
        if self._admission is not None:
            released = self._release_admission(self._admission)
            if released.cleanup_status is not CleanupStatus.CLEANED:
                self._notice("Output cleanup remains pending.")
                self._refresh_shell()
                return
        if self._lifecycle.phase is RunPhase.FAILED:
            self._settle_failed_cleanup()
            reset = self._lifecycle.reset()
            if reset.phase is not RunPhase.IDLE:
                self._notice("Standard cleanup remains pending.")
                self._refresh_shell()
                return
        self._refresh_poni_fact()
        if not self._start_permitted()[0]:
            self._refresh_shell()
            return
        capture = pipeline.begin()
        if not isinstance(capture, StartCapture):
            self._render_start_outcome(capture)
            return
        self._begin_admission(capture)

    def _hold_terminal_for_paint(self, event: StandardRunEvent, held: tuple[StandardRunEvent, ...]) -> bool:
        """Hold a Run's end, and the events after it, while the view has yet to draw frames whose curves the Run kept
        after their output was released (_undrawn_elsewhere): a fast Run outruns the paint, and of the outputs other
        than the one it shows, the end's Browse keeps only the curves already drawn (maintainer, 2026-10-26: "the
        painting can lag if a norm channel is chosen, but it shouldn't skip frames at the end of the run"). The kept
        curves (RunDisplayState.keep_released_1d) let the next refreshes draw them; the drain lets the end go on as
        _TERMINAL_PAINT_STALL_S and _TERMINAL_PAINT_HOLD_S say. True when held."""
        if (event is self._terminal_released or event.kind is StandardEventKind.FAILED
                or self._batch_terminal.active
                or self._preferences.plot_mode not in {"Overlay", "Waterfall", "Average", "Sum"}):
            return False
        undrawn = len(self._undrawn_elsewhere(event))
        if not undrawn:
            return False
        now = time.monotonic()
        self._terminal_hold = (tuple(held), undrawn, now, now)
        self._scientific_repaint_pending = True
        self._ensure_timer()
        return True

    def _undrawn_elsewhere(self, event: StandardRunEvent) -> tuple[DisplayFrameKey, ...]:
        """The selected frames the view has neither drawn nor refused whose curves the Run kept after their output was
        released (kept_curve_ids): the end's Browse brings the shown output's frames back itself, and a frame with no
        kept curve could not be drawn, so only these are waited for."""
        kept_curve_ids = getattr(self._run_executor, "kept_curve_ids", None)
        kept = frozenset() if kept_curve_ids is None else kept_curve_ids(event.run_identity)
        return tuple(frame for frame in self._context_controller.unpainted_trace_frames() if id(frame) in kept)

    def _failed_cleanup_pending(self) -> bool:
        """A failed Run whose owners have not closed: its cleanup was still pending at its end."""
        return (self._lifecycle.phase is RunPhase.FAILED and not self._lifecycle.reset_permitted
                and self._lifecycle.attempt_run_identity is not None)

    def _settle_failed_cleanup(self) -> bool | str:
        """A failed Run whose cleanup was still pending at its end: close it again, and once that is clean the page can
        reset; True when its owners closed now (beamline 2026-10-26: after a Live Run failed, Run and the browser's
        scans stayed locked on "Standard cleanup remains pending", with nothing to retry it), or the notice when it was
        given up (_give_up_failed_cleanup). The drain retries it about once a second (_FAILED_CLEANUP_RETRY_S), and Run
        once more."""
        identity, executor, pipeline = self._lifecycle.attempt_run_identity, self._run_executor, self._pipeline
        if not self._failed_cleanup_pending() or executor is None or pipeline is None:
            return False
        self._failed_cleanup_retried_at = time.monotonic()
        peek = getattr(executor, "cleanup_receipt", None)
        prior = None if peek is None else peek(identity)
        given_up = (self._give_up_failed_cleanup(identity, executor, prior)
                    if executor_closed_is_valid(prior, identity)
                    and prior.cleanup_status is CleanupStatus.CLEANUP_PENDING else None)
        if given_up is None:
            try:
                receipt = executor.close(identity, background=True)
            except Exception as error:
                self._error_notice("Standard cleanup failed", error)
                receipt = ExecutorClosed(identity, CleanupStatus.CLEANUP_PENDING,
                                         primary=detach_exception(error, "executor.close"))
            if not executor_closed_is_valid(receipt, identity) or receipt.cleanup_status is not CleanupStatus.CLEANED:
                given_up = self._give_up_failed_cleanup(identity, executor, receipt)
                if given_up is None:
                    return False
        self._failed_cleanup_since = None
        pipeline.owners_closed(OwnersClosed(identity))
        if given_up is not None:
            _LOG.warning("%s [RUN-CLEANUP]", given_up)
        return (given_up or True) if self._lifecycle.reset_permitted else False

    def _give_up_failed_cleanup(self, identity: RunIdentity, executor, receipt: ExecutorClosed) -> str | None:
        """Once a failed Run's cleanup retries have failed for _FAILED_CLEANUP_GIVE_UP_S, the executor gives it up, so
        Run and the scans unlock, and the notice names the outputs it still holds (maintainer's pick 2026-10-26, "Add
        the time limit"); None until then, or while the executor keeps it (a thread still runs for it)."""
        if not executor_closed_is_valid(receipt, identity):
            return None
        failure = receipt.cleanup_failures[-1] if receipt.cleanup_failures else receipt.primary
        if failure is None:  # an in-flight retry is not another failure and must not replace its clock
            return None
        signature = (failure.operation, failure.type_module, failure.type_qualname, failure.message)
        now, since = time.monotonic(), self._failed_cleanup_since
        if since is None or since[0] is not identity or since[1] != signature:
            self._failed_cleanup_since = (identity, signature, now)
            return None
        give_up = getattr(executor, "give_up", None)
        held = (None if now - since[2] < _FAILED_CLEANUP_GIVE_UP_S or give_up is None
                else give_up(identity, observed=receipt))
        if held is None:
            return None
        lead = f"Run unlocked: the failed Run's cleanup did not finish in {_FAILED_CLEANUP_GIVE_UP_S:.0f} s"
        if not held:
            return f"{lead}; if a later Run cannot write one of its outputs, restart xdart."
        return (f"{lead}. {', '.join(Path(path).name for path in held)} stays as the failure left it (Replace rebuilds "
                "it); until xdart restarts, a new Run skips it.")

    def _begin_admission(self, capture: StartCapture) -> None:
        pipeline = self._pipeline
        executor = self._run_executor
        if pipeline is None:
            return
        if executor is None:
            self._render_start_outcome(
                pipeline.refuse(
                    capture, StartRefusal.OUTPUT_PREFLIGHT
                )
            )
            return
        try:
            token = executor.begin_admission(capture)
        except Exception as error:
            self._render_start_outcome(
                pipeline.refuse(
                    capture, StartRefusal.OUTPUT_PREFLIGHT
                )
            )
            self._error_notice("Output admission failed", error)
            return
        self._admission = token
        self._retain_outgoing_display = True
        self._progress = ProgressProjection(
            detail="Checking output targets…"
        )
        # Project the phase/readiness lock immediately, while retaining the
        # outgoing browser and scientific presentation until the new run's
        # first accepted frame.  This keeps Run-click feedback prompt without
        # restoring the retired Run-click display flicker.
        self._refresh_shell(preserve_display=True)
        self._ensure_timer()

    def _forget_stale_grouping(self, token):
        """C-13 (his pick, 2026-11-13: "Fix first, then push (Recommended)"): the scan's stored images-per-point
        grouping no longer fits its counts (it was answered while the scan recorded); it is forgotten, from the card
        and the Source, and the Run starts again with the scan as it is now."""
        prior = self._intents.snapshot()
        if prior.revision != token.revision:
            self._notice('The Source changed; press Run again.')
            return
        candidate = prior.thaw()
        spec = candidate.source_spec
        self.point_images.forget_choice(spec)
        candidate.source_spec = replace(spec, options={key: value for key, value in spec.options.items()
                                                      if key != 'point_images'})
        candidate = self.point_images.apply_intent(candidate)
        committed = self._intents.commit(candidate, expected_revision=prior.revision)
        if type(committed) is not IntentCommitAccepted:
            self.point_images.restore_intent(self._intents.snapshot().thaw())
            self._notice('The Source changed; press Run again.')
            return
        self._reconcile_snapshot(prior, committed.snapshot)
        self._notice("The scan's stored images-per-point grouping no longer fits its images (it was confirmed while "
                     "the scan recorded): it is forgotten, and the scan is processed as it is now.")
        self._begin_run()

    def _poll_admission(self) -> bool:
        state = self._admission_state
        token = None if state is None else state.token
        executor = self._run_executor
        pipeline = self._pipeline
        if token is None or executor is None or pipeline is None:
            return False
        if state is not None and state.releasing:
            self._release_admission(token)
            return True
        result = None if state is None else state.admission_receipt
        if result is None:
            try:
                result = executor.poll_admission(token)
            except Exception as error:
                result = AdmissionFailure(
                    token, f"{type(error).__name__}: {error}"
                )
        if result is None:
            return False
        if type(result) is AdmissionFailure:
            _LOG.warning("Output admission failed: %s", result.reason)
            released = self._release_admission(token)
            self._render_start_outcome(
                pipeline.refuse(
                    token, StartRefusal.OUTPUT_PREFLIGHT
                )
            )
            self._notice(f"Output admission failed: {result.reason}")
            if released.cleanup_status is not CleanupStatus.CLEANED:
                self._notice("Output cleanup remains pending.")
            elif result.point_images is not None:
                prior = self._intents.snapshot()
                if prior.revision != token.revision:
                    self._notice('The Source changed; press Run again to confirm the current scan.')
                elif type(prior.thaw().source_spec) is DirectorySourceSpec:
                    self._notice('A Folder Run cannot apply an images-per-point grouping. Select the scan as the Source.')
                elif self.point_images.confirm((result.point_images,), self, current=lambda: (
                    not self._closing and not self._closed and self._intents.snapshot().revision == prior.revision
                )):
                    candidate = self.point_images.apply_intent(prior.thaw())
                    committed = self._intents.commit(candidate, expected_revision=prior.revision)
                    if type(committed) is IntentCommitAccepted:
                        self._reconcile_snapshot(prior, committed.snapshot, retrying_grouping=True)
                        self._begin_run()
                    else:
                        self.point_images.restore_intent(self._intents.snapshot().thaw())
                        self._notice('The Source changed; press Run again to confirm the current scan.')
                else:
                    self._notice('Grouping not confirmed; scan unprocessed.')
                self.point_images.finish_run()
            elif result.stale_point_images:
                self._forget_stale_grouping(token)
            elif result.append_refused:
                self._confirm_append_overwrite(result)
            else:
                self._open_warning("Run not started", result.reason)
            return True
        if type(result) is not AdmissionReceipt:
            self._release_admission(token)
            self._render_start_outcome(
                pipeline.refuse(
                    token, StartRefusal.OUTPUT_PREFLIGHT
                )
            )
            return True
        current = self._context_controller.run_identity
        if not _retirement_receipt_is_current(
            result.display_retirement, current
        ):
            # A clean receipt for "no display" (or for another run) cannot
            # authorize replacing the exact historical display still owned by
            # this page.  Retry is reserved for an exact proof whose Browse
            # cleanup is still finishing; an identity mismatch is terminal for
            # this admission attempt.
            self._release_admission(token)
            self._render_start_outcome(
                pipeline.refuse(
                    result, StartRefusal.OUTPUT_PREFLIGHT
                )
            )
            self._notice(
                "Output admission failed: prior display retirement was not "
                "proved."
            )
            return True
        if not self._context_controller.apply_display_retirement(
            result.display_retirement
        ):
            # Browse/display cleanup may complete one event-loop turn after
            # admission.  Retain the exact receipt and retry internally; this
            # transient must not consume the user's Run click or fail a run.
            self._admission_state = replace(
                state,
                admission_receipt=result,
                retirement_receipt=result.display_retirement,
            )
            self._progress = ProgressProjection(
                detail="Finishing prior display cleanup…"
            )
            self._ensure_timer()
            return True
        self._admission_state = replace(
            state,
            admission_receipt=result,
            retirement_receipt=result.display_retirement,
            retirement_applied=True,
        )
        if self._intents.snapshot().revision != result.revision:
            self._release_admission(token)
            self._render_start_outcome(
                pipeline.refuse(
                    result, StartRefusal.OUTPUT_PREFLIGHT
                )
            )
            return True
        return not self._launch(token, result)

    def _sync_metadata_question(self, executor) -> None:
        """Live Auto's one question per Run (maintainer, 2026-10-26: his pick "Once per Run"): whether it expects a
        metadata sidecar, asked while a frame waits for one and none has been found. The box leaves the page usable
        and closes once the Run settles: an answer, a sidecar found, or none within the sidecar limit."""
        identity = self._lifecycle.active_run_identity
        pending = getattr(executor, "pending_metadata_question", None)
        question = None if identity is None or pending is None else pending(identity)
        dialog = self._metadata_question_dialog
        if question is None:
            if dialog is not None:
                self._metadata_question_dialog = None
                dialog.close()
            return
        if dialog is not None:
            return
        if self._metadata_question_shown_for is identity:
            return  # a dismissed question remains unanswered, without reopening
        self._metadata_question_shown_for = identity
        image, output = question
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle("Metadata sidecar")
        dialog.setIcon(QtWidgets.QMessageBox.Icon.Question)
        dialog.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        dialog.setText(f"No metadata sidecar has been found for {image} ({output}), nor for any other image "
                       "in this Run.")
        dialog.setInformativeText(
            "Does each image of this Run have a metadata sidecar?\n\n"
            "Yes: each image waits for its own sidecar.\n"
            "No: images are processed without metadata.\n\n"
            "With no answer, images are processed without metadata after 150 s.")
        expected = dialog.addButton(QtWidgets.QMessageBox.StandardButton.Yes)
        expected.setToolTip("Expect the same metadata sidecar format for every image in this Run.")
        without = dialog.addButton(QtWidgets.QMessageBox.StandardButton.No)
        without.setToolTip("Process this Run without reading image metadata sidecars.")
        dialog.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)

        def finished(_result: int) -> None:
            if self._metadata_question_dialog is dialog:
                self._metadata_question_dialog = None
            button = dialog.clickedButton()
            if button is not None:
                executor.answer_metadata_question(identity, button is expected)

        dialog.finished.connect(finished)
        self._metadata_question_dialog = dialog
        dialog.show()

    def _confirm_append_overwrite(self, failure: AdmissionFailure) -> None:
        snapshot = self._intents.snapshot()
        if (snapshot.revision != failure.token.revision
                or snapshot.thaw().output_mode != "Append"
                or not self._start_permitted()[0]):
            return
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle("Cannot append to existing output")
        dialog.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        dialog.setText("The existing output is incompatible with this Append run.")
        dialog.setInformativeText(
            "Overwrite the existing output and restart from the beginning with "
            "the selected settings, or cancel to keep the saved results."
        )
        dialog.setDetailedText(failure.reason)
        overwrite = dialog.addButton("Overwrite", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)

        def finished(_result: int) -> None:
            if (dialog.clickedButton() is not overwrite
                    or self._intents.snapshot().revision != snapshot.revision
                    or not self._start_permitted()[0]):
                return
            self._edit_run_strip(ShellCommandKind.SET_OUTPUT_POLICY, "Overwrite")
            self._run_action()

        dialog.finished.connect(finished)
        dialog.open()

    def _launch(
        self, token: AdmissionToken, receipt: AdmissionReceipt
    ) -> bool:
        pipeline = self._pipeline
        if pipeline is None:
            return False
        # Start validates this final intent revision and owns normalization of
        # the captured source; normalization is not a new user source choice.
        auto_motor = self._source_selection.automatic_motor_for(self._intents.snapshot())
        outcome = pipeline.start(receipt)
        if isinstance(outcome, StartLaunched):
            self._admission = None
            self._launch_notice_identity = outcome.run_identity
            self._launch_auto_motor = (
                auto_motor if outcome.configuration.gi.enabled
                and auto_motor == outcome.configuration.gi.incidence_motor
                else None
            )
            self._launch_energy_announced = False
            self._bind_native_plot_axis_to_run(
                outcome.run_identity,
                outcome.configuration,
            )
            ScatteringWorkspace._clear_presentation_targets(self)
            launched_source = outcome.source_capture.source
            self._source_selection.set_launched_source(
                launched_source,
                outcome.run_identity,
                live_mode=outcome.configuration.live_mode,
            )
            self._processed_browser.begin_follow(outcome.run_identity, save_path=outcome.configuration.save_path,
                                                 project_root=outcome.configuration.project_root)
            retirement = self._batch_terminal.begin_run(
                outcome.run_identity,
                batch_mode=outcome.configuration.batch_mode,
                visible_progress=ProgressProjection(detail="Run started"),
            )
            self._apply_batch_retirement(retirement)
            self._run_frame_seen = False
            self._last_live_plot_at = None
            self._scientific_repaint_pending = False
            self._waterfall_candidate_count = 0
            self._quartile_refresh_identity = (
                outcome.run_identity
                if os.environ.get(
                    "XDART_PERF_QUARTILES", "",
                ).strip() == "1"
                else None
            )
            self._quartile_refresh_seconds = [0.0, 0.0, 0.0, 0.0]
            self._processed_browser.set_transient_frame(None)
            self._processed_browser.mark_transient_catalog_barrier(None)
            self._artifact_progress.clear()
            self._progress = ProgressProjection(
                detail="Run started"
            )
            # A usable but suspicious flat or dark (median far from 1, many
            # masked pixels) runs; say so where the run starts.
            warnings = getattr(receipt.scientific_assets, "correction_warnings", ())
            self._notice("; ".join(item[:1].upper() + item[1:] for item in warnings))
            self._refresh_shell(preserve_display=True)
            self._ensure_timer()
            return True
        self._release_admission(token)
        if isinstance(outcome, StartRecaptureRequired):
            replacement = pipeline.recapture(outcome)
            if isinstance(replacement, StartCapture):
                outcome = pipeline.refuse(
                    replacement, StartRefusal.OUTPUT_PREFLIGHT
                )
            else:
                outcome = replacement
        self._render_start_outcome(outcome)
        return False

    def _release_admission(
        self, token: AdmissionToken
    ) -> AdmissionReleased:
        executor = self._run_executor
        if executor is None:
            raise RuntimeError("no admission executor")
        state = self._admission_state
        if state is None or state.token is not token:
            return AdmissionReleased(
                token, CleanupStatus.CLEANUP_PENDING
            )
        released = state.release_receipt
        retirement = state.retirement_receipt
        retirement_applied = state.retirement_applied
        if (
            released is None
            or released.cleanup_status is not CleanupStatus.CLEANED
        ):
            try:
                candidate = executor.release_admission(token)
            except Exception:
                candidate = None
            if _admission_release_is_exact(candidate, token):
                released = candidate
                current = self._context_controller.run_identity
                if (
                    retirement is None
                    or not _retirement_receipt_is_current(
                        retirement, current
                    )
                ):
                    retirement = candidate.display_retirement
            else:
                released = AdmissionReleased(
                    token, CleanupStatus.CLEANUP_PENDING
                )

        if not retirement_applied and retirement is not None:
            retirement_applied = (
                self._context_controller.apply_display_retirement(
                    retirement
                )
            )

        # Applied retirement detaches the visible pixels from all context
        # ownership.  A refused launch must not erase them before another
        # accepted frame is ready to paint.
        self._retain_outgoing_display = retirement_applied

        state = _AdmissionPageOwner(
            token=token,
            releasing=True,
            release_receipt=released,
            admission_receipt=state.admission_receipt,
            retirement_receipt=retirement,
            retirement_applied=retirement_applied,
        )
        retirement_pending = (
            not retirement_applied
            and retirement is not None
            and _retirement_receipt_is_current(
                retirement,
                self._context_controller.run_identity,
            )
        )
        if (
            released.cleanup_status is CleanupStatus.CLEANED
            and not retirement_pending
        ):
            self._admission_state = None
        else:
            self._admission_state = state
            if not self._closing and not self._closed:
                self._ensure_timer()
        self._retry_deferred_gi_motor_default()
        return released

    def _stop_run(self) -> None:
        if self._closing or self._closed:
            return
        token = self._admission
        if token is not None:
            self._release_native_plot_axis_transition_for_retry()
            released = self._release_admission(token)
            self._refuse_preparing(token)
            if released.cleanup_status is not CleanupStatus.CLEANED:
                self._notice("Output cleanup remains pending.")
            self._retry_deferred_gi_motor_default()
            self._refresh_shell()
            return
        try:
            # A launched Stop can still publish and paint a saved partial.
            # Terminal Browse owns consumption or release of its axis receipt.
            ScatteringWorkspace._flush_presentation_target(self)
            self._context_controller.stop()
        except Exception as error:
            self._error_notice("Standard stop dispatch failed", error)
            return
        self._progress = replace(
            self._progress, detail="Stopping run…"
        )
        self._batch_terminal.record_stop(self._progress)
        self._refresh_shell()
        self._ensure_timer()

    def _batch_navigation_facts(
        self, frame: DisplayFrameKey | None,
    ) -> BatchNavigationFacts:
        controller = self._context_controller
        navigation = controller.navigation
        selection = controller.selection
        return (
            controller.run_identity,
            navigation.frames[-1] if navigation.frames else None,
            navigation.current,
            navigation.selected,
            bool(frame is not None and controller.owns_frame(frame)),
            None if selection is None else selection.display_generation,
        )

    def _apply_batch_retirement(
        self, effect: BatchTerminalDecision, *, release_display: bool = False,
    ) -> None:
        owner = effect.presentation
        if effect.action == RETIRE and owner is not None and owner.awaiting_full_raw:
            self._context_controller.clear_full_raw()
            self._detector_demand_frame = None
        if effect.action == RETIRE and release_display:
            self._retain_outgoing_display = False

    def _retire_batch_presentation(
        self, *, release_display: bool = True, force: bool = False,
    ) -> None:
        self._apply_batch_retirement(
            self._batch_terminal.retire(
                force=force,
            ),
            release_display=release_display,
        )

    def _resolve_batch_full_raw(
        self, identity: RunIdentity, frame: DisplayFrameKey,
    ) -> tuple[str, str]:
        if self._preferences.detector_mode != "full":
            return FULL_READY, ""
        controller = self._context_controller
        selection = controller.selection
        available, reason = controller.full_raw_availability()
        navigation = controller.navigation
        if not (
            available
            and selection is not None
            and controller.run_identity is identity
            and navigation.current is frame
            and navigation.selected == (frame,)
        ):
            return (
                FULL_REFUSED,
                reason
                or "Batch terminal Full Raw owner was not exact; prior display retained.",
            )
        self._detector_scope_owner = selection.owner
        self._detector_demand_frame = frame
        resident, _pending, diagnostic = controller.full_raw_status()
        self._preferences = replace(
            self._preferences,
            detector_available=True,
            detector_pending=not resident,
            detector_diagnostic="" if resident else diagnostic or "",
        )
        if resident:
            return FULL_READY, ""
        if controller.request_full_current() is not None:
            self._ensure_timer()
            return FULL_REQUESTED, ""
        refused = diagnostic or "Batch terminal Full Raw request was refused."
        self._preferences = replace(
            self._preferences,
            detector_pending=False,
            detector_diagnostic=refused,
        )
        return (
            FULL_REFUSED,
            "Batch terminal Full Raw request was refused; prior display retained.",
        )

    def _show_launch_notice(self, event: StandardRunEvent) -> None:
        """Render only fresh launch clauses, without retaining scientific status."""
        if (event.run_identity is not self._launch_notice_identity
                or self._progress.terminal
                or self._lifecycle.phase is not RunPhase.RUNNING):
            return
        clauses = []
        if event.detail and not self._launch_energy_announced:
            clauses.append(event.detail)
            self._launch_energy_announced = True
        if self._launch_auto_motor is not None:
            clauses.append(f"GI Auto selected incidence motor {self._launch_auto_motor}.")
            self._launch_auto_motor = None
        if clauses:
            text = " ".join(clauses)
            # a directory Run keeps its file count and carries the clause as one of its notes (P2 terminal-review
            # N2: the count was hidden until the next progress)
            files = self._progress.directory_files
            self._progress = replace(self._progress, detail=text, directory_files=None if files is None else
                                     replace(files, notes=(*files.notes, text)))
            self._refresh_shell(preserve_scientific=True)
            self.noticeChanged.emit(text)

    def _advance_batch_terminal(self, event: StandardRunEvent) -> BatchTerminalDecision:
        controller = self._batch_terminal
        latest = controller.latest_frame
        context = self._context_controller
        preparation = controller.begin_terminal(
            event, self._batch_navigation_facts(latest),
        )
        if preparation.notice:
            self._notice(preparation.notice)
        frame = preparation.frame
        if preparation.action != SELECT or frame is None:
            return preparation
        selected = context.select_navigation(frame, (frame,))
        full_raw, diagnostic = (
            self._resolve_batch_full_raw(event.run_identity, frame)
            if selected else (FULL_READY, "")
        )
        effect = controller.complete_terminal(
            frame,
            self._batch_navigation_facts(frame),
            full_raw=full_raw,
            diagnostic=diagnostic,
        )
        if effect.notice:
            self._notice(effect.notice)
        if effect.frame is not None:
            self._follow_processed_artifact(effect.frame)
        return effect

    def _consume_batch_display(self, event: StandardRunEvent) -> tuple[bool, bool]:
        controller = self._context_controller
        owner = self._batch_terminal.presentation
        frame = None if owner is None else owner.frame
        effect = self._batch_terminal.inspect_display_event(
            event, self._batch_navigation_facts(frame),
        )
        if effect.action == PASS_THROUGH:
            return False, False
        owner = effect.presentation
        if effect.action != QUALIFY or owner is None:
            return True, False
        payload = controller.qualify_display_event(event)
        accepted = self._batch_terminal.accept_qualified_display(
            owner,
            event,
            payload.frame_key
            if type(payload) is StandardDisplayPayload
            else None,
        )
        if accepted:
            self._preferences = replace(
                self._preferences,
                detector_available=True,
                detector_pending=False,
                detector_diagnostic="",
            )
        return True, accepted

    def _batch_ready_to_paint(self) -> BatchTerminalPresentation | None:
        owner = self._batch_terminal.presentation
        frame = None if owner is None else owner.frame
        return self._batch_terminal.ready_to_paint(
            self._batch_navigation_facts(frame)
        )

    def _paint_batch_terminal(
        self, owner: BatchTerminalPresentation,
    ) -> bool:
        if self._batch_ready_to_paint() is not owner:
            return False
        self._consume_native_plot_axis_transition(owner.run_identity)
        retained = self._retain_outgoing_display
        self._retain_outgoing_display = False
        revision = self._shell_revision
        self._refresh_event_shell(
            suppress_detector_demand=True,
            allow_batch_terminal_paint=True,
        )
        applied = (
            self._batch_terminal.presentation is owner
            and self._shell_revision > revision
        )
        completed = self._batch_terminal.complete_paint(
            owner, applied=applied,
        )
        if not completed and self._batch_terminal.presentation is owner:
            self._retain_outgoing_display = retained
        return completed

    def _clear_presentation_targets(self) -> None:
        """Clear the Run's paced targets. The display background stays: it follows every frame, pattern, scan and
        file drawn (LIVE-1218-VIEWER2D-BG; his words: "the whole idea is to apply it across frames", "If it is
        dropped on selection change what is the point of it at all?"). It goes at Clear BG, a processing or
        detector mode change, Clear 1D, an edit of what its values mean (``_BACKGROUND_GRID_FIELDS``) and close."""
        getattr(self, "_presentation_targets", []).clear()
        self._presentation_run_identity = None

    def _presentation_pacing_active(self, identity: RunIdentity) -> bool:
        controller = self._context_controller
        context, selection = controller.acquisition_context, controller.selection
        return (
            self._lifecycle.phase is RunPhase.RUNNING
            and self._lifecycle.active_run_identity is identity
            and controller.run_identity is identity
            and not self._batch_terminal.active
            and self._preferences.plot_mode == "Single"
            and self._processed_browser.auto_last
            and context is not None
            and selection is not None
            and selection.kind is ContextKind.ACQUISITION
            and selection.names(context)
            and selection.owner == context.hydration_owner
        )

    def _select_presentation_target(
            self, identity: RunIdentity, frame: DisplayFrameKey) -> bool:
        controller = self._context_controller
        if (
            frame.run_identity is not identity
            or controller.run_identity is not identity
            or not controller.owns_frame(frame)
        ):
            return False
        return controller.select_navigation(frame, (frame,))

    def _queue_presentation_target(
            self, identity: RunIdentity, frame: DisplayFrameKey) -> None:
        if self._presentation_run_identity is not identity:
            self._clear_presentation_targets()
            self._presentation_run_identity = identity
        self._presentation_targets.append(frame)

    def _advance_presentation_target(self) -> bool:
        identity = getattr(self, "_presentation_run_identity", None)
        if identity is None:
            # Nothing paced, nothing to clear. Every drain tick passes here; it released every display background
            # once drawn before LIVE-1218-VIEWER2D-BG ("immediately reset").
            return False
        if not self._presentation_pacing_active(identity):
            self._clear_presentation_targets()
            return False
        while self._presentation_targets:
            frame = self._presentation_targets.popleft()
            if self._select_presentation_target(identity, frame):
                if not self._presentation_targets:
                    self._presentation_run_identity = None
                return True
        self._clear_presentation_targets()
        return False

    def _flush_presentation_target(self) -> bool:
        identity = getattr(self, "_presentation_run_identity", None)
        targets = tuple(getattr(self, "_presentation_targets", ()))
        ScatteringWorkspace._clear_presentation_targets(self)
        if identity is None:
            return False
        return any(self._select_presentation_target(identity, frame)
                   for frame in reversed(targets))

    def _select_scan(
        self, value: object, *, is_directory: bool = False, reopen: bool = False,
        retry: _DeferredBrowseReopen | None = None,
    ) -> None:
        if type(value) is not str or not value:
            return
        if type(is_directory) is not bool or type(reopen) is not bool:
            return
        # A newer selection replaces a click kept for retry (a retry re-arms itself below if refused again).
        self._deferred_browse_reopen = None
        self._abandon_reintegrate_display_owner()
        successor = self._processed_browser.pending_reintegrate_successor
        if (
            successor is not None
            and successor.phase is ReintegrateSuccessorPhase.CANCELLING
            and successor.request is not None
        ):
            self._deferred_browse_selection = _DeferredBrowseSelection(
                successor.request, value, is_directory,
            )
            self._ensure_timer()
            return
        terminal_request = self._processed_browser.terminal_request
        if is_directory:
            self._set_browser_directory(value, explicit=True)
            return
        self._retire_batch_presentation()
        normalized = os.path.normcase(os.path.abspath(os.path.expanduser(value)))
        same_terminal_target = (
            terminal_request is not None
            and normalized == terminal_request.source_path
        )
        if not self._release_browse_1d_debt():
            if retry is not None:
                # A kept click is not lost to this separate debt: it tries again on a later tick.
                self._keep_browse_reopen(value, reopen, retry.refusal, retry)
                return
            self._notice("Browse 1-D cache release remains pending.")
            # QListWidget highlights the clicked row before dispatching this
            # command.  Debt refusal has not changed display custody, so
            # immediately replay the authoritative Browser projection rather
            # than leaving old science under a false new selection.
            self._refresh_shell(preserve_scientific=True)
            self._ensure_timer()
            return
        if (
            not reopen
            and (terminal_request is None or same_terminal_target)
            and self._context_controller.select_browser_target(value)
        ):
            self._notice("")
            ScatteringWorkspace._show_every_browse_frame(self)
            self._refresh_shell()
            return
        click_started = time.perf_counter()
        try:
            request = self._context_controller.begin_browse(
                value,
                source_root=(
                    self._intents.snapshot().thaw().project_root or None
                ),
            )
        except Exception as error:
            if not self._context_controller.browse_lifecycle_admissible():
                # A Run that is running keeps Browse closed: say so, without a traceback, and keep the row the
                # Browser shows (beamline 2026-10-25: a click during Live logged "Browse refused" with one).
                self._notice("Browse is unavailable while a Run is running; pause or stop it to open another scan.")
                if not self._closed:
                    self._refresh_shell()  # as _error_notice replays the Browser after any other refusal
            elif type(error) is BrowseCleanupPending and not (self._closing or self._closed):
                self._keep_browse_reopen(
                    value, reopen,
                    f"Browse refused: {detached_exception_strings(error)[2]}", retry,
                )
            else:
                self._error_notice("Browse refused", error)
            if self._context_controller.browse_pending:
                self._ensure_timer()
            return
        self._all_frames_open = request
        self._browse_follow_directory = self._processed_browser.directory
        self._click_perf = _ClickBrowsePerf(request, click_started) if _click_perf_enabled() else None
        if terminal_request is not None and request is not terminal_request:
            self._processed_browser.retire_terminal(
                terminal_request
            )
        self._notice("")
        # A submitted Browse request is still only intent.  The prior
        # selection remains authoritative until poll_browse adopts the exact
        # ready context; do not let Qt's optimistic row highlight claim the
        # new artifact early.
        self._refresh_shell(preserve_scientific=True)
        self._ensure_timer()

    def _keep_browse_reopen(
        self, value: str, reopen: bool, refusal: str, retry: _DeferredBrowseReopen | None,
    ) -> None:
        """Keep a click refused only while an earlier Browse cleanup settles; _replay_browse_reopen opens it then."""
        now = time.monotonic()
        if retry is None:
            deadline, interval = now + _BROWSE_REOPEN_LIMIT_S, _BROWSE_REOPEN_FIRST_RETRY_S
        else:
            deadline, interval = retry.deadline, retry.retry_interval * 2.0
        if now >= deadline:
            self._give_up_browse_reopen(refusal)
            return
        self._deferred_browse_reopen = _DeferredBrowseReopen(
            value, reopen, deadline, now + interval, interval, refusal,
        )
        if retry is None:
            self._notice(_browse_reopen_notice(value))
        # As after the 1-D debt refusal: the Browser highlighted the clicked row, so show what is still selected.
        self._refresh_shell(preserve_scientific=True)
        self._ensure_timer()

    def _give_up_browse_reopen(self, refusal: str) -> None:
        self._deferred_browse_reopen = None
        _LOG.warning("%s; stopped waiting after %.0f s to open the selected scan", refusal, _BROWSE_REOPEN_LIMIT_S)
        self._notice(refusal)
        if not self._closed:
            self._refresh_shell()

    def _replay_browse_reopen(self) -> bool:
        """Open a kept click once the shown scan's reads and any cancelled open have settled; give up at the limit."""
        deferred = self._deferred_browse_reopen
        if deferred is None:
            return False
        controller = self._context_controller
        if not controller.browse_lifecycle_admissible():
            # A Run resumed or started: Browse waits for it, so the kept click lapses quietly.
            self._deferred_browse_reopen = None
            if self._notice_text == _browse_reopen_notice(deferred.value):
                self._notice("")
            return True
        now = time.monotonic()
        if now >= deferred.deadline:
            self._give_up_browse_reopen(deferred.refusal)
            return True
        if (now < deferred.next_attempt or controller.browse_pending
                or controller.browse_preview_polling_needed):
            return False
        self._select_scan(deferred.value, reopen=deferred.reopen, retry=deferred)
        return True

    def _select_every_frame(self) -> bool:
        """Show All's selection, the one-shot and the All frames toggle turned on alike: every frame the shown context
        holds, through the navigation owner, with no paint of its own (the caller refreshes)."""
        self._retire_batch_presentation()
        self._retain_outgoing_display = False
        ScatteringWorkspace._clear_presentation_targets(self)
        self._shell.browser.cancel_pending_frame_selection()
        navigation = self._context_controller.navigation
        return bool(navigation.frames) and self._context_controller.select_navigation(
            navigation.current, navigation.frames)

    def _all_frames_applies(self) -> bool:
        """All frames is on, the plot is Single, Overlay or Waterfall and a Browse result is shown (ALL-FRAMES-128). A
        Run's own frames keep their rules: each arrival already joins an Overlay/Waterfall. An owner without Browser
        state reads it as off, as the preference editor reads its other optional parts."""
        if getattr(getattr(self, "_processed_browser", None), "all_frames", False) is not True:
            return False
        selection = self._context_controller.selection
        return (self._preferences.plot_mode in ALL_FRAMES_PLOT_MODES
                and selection is not None and selection.kind is ContextKind.BROWSE)

    def _recheck_scan(self, value: object) -> None:
        """A click on the shown result: reopen it only if its file changed since it was loaded (BROWSE-CLICK-128)."""
        if type(value) is not str or not value:
            return
        controller = self._context_controller
        request = None
        started = time.perf_counter()
        if not (controller.viewer_1d_owned or controller.viewer_2d_owned):
            try:
                request = controller.begin_browse_recheck(value)
            except RuntimeError:
                return  # another open or a cleanup is pending; the click changes nothing
        if request is None:
            # Not the shown result: an ordinary click on it.
            self._handle_shell_command(ShellCommand(ShellCommandKind.SELECT_SCAN, value, path=("artifact",)))
            return
        self._click_perf = _ClickBrowsePerf(request, started) if _click_perf_enabled() else None
        self._ensure_timer()

    def _finish_recheck(self, outcome: BrowseLoadOutcome) -> None:
        """Keep an unchanged result exactly as it is; reopen a changed one on the frame shown ("Keep my frame")."""
        perf = self._click_perf
        if perf is not None and perf.request is outcome.request:
            self._click_perf = None
            if outcome.status is BrowseLoadStatus.UNCHANGED:
                try:
                    _LOG.info(
                        "[PERF-BROWSE-CLICK] source=%s token=%s generation=%d recheck=unchanged t=%.3fs",
                        outcome.request.source_path, outcome.request.token, outcome.request.load_generation,
                        time.perf_counter() - perf.started_at,
                    )
                except Exception:
                    pass
        if outcome.status is not BrowseLoadStatus.CHANGED:
            return
        navigation = self._context_controller.navigation
        current = navigation.current
        labels = tuple(frame.local_frame_label for frame in navigation.selected)
        before = self._all_frames_open
        self._select_scan(outcome.request.display_path or outcome.request.source_path, reopen=True)
        request = self._all_frames_open
        self._recheck_reload = (
            None if current is None or request is None or request is before
            else (request, current.local_frame_label, labels)
        )

    def _restore_rechecked_frame(self, request: BrowseLoadRequest, ready: bool) -> None:
        """Return a changed result's reopen to the frame it showed, if that frame is still in the file."""
        pending = self._recheck_reload
        if pending is None or pending[0] is not request:
            return
        self._recheck_reload = None
        if not ready:
            return
        _request, label, labels = pending
        navigation = self._context_controller.navigation
        by_label = {frame.local_frame_label: frame for frame in navigation.frames}
        current = by_label.get(label)
        if current is None:
            return  # that frame left the file: the open's own first frame
        selected = (
            navigation.frames if ScatteringWorkspace._all_frames_applies(self)
            else tuple(by_label[item] for item in labels if item in by_label) or (current,)
        )
        self._context_controller.select_navigation(current, selected)

    def _stamp_click_perf(self, traced: bool, imaged: bool) -> None:
        """Log a click's first painted trace and its current image once each, for that click's own context."""
        perf = self._click_perf
        if perf is None or perf.worker is None:
            return
        if self._context_controller.capture_loaded_browse(perf.request) is None:
            return
        elapsed = time.perf_counter() - perf.started_at
        if traced and perf.first_trace_s is None:
            perf.first_trace_s = elapsed
            _log_click_perf(perf, "first-trace", elapsed)
        if imaged and perf.image_s is None:
            perf.image_s = elapsed
            _log_click_perf(perf, "image", elapsed)
        if perf.first_trace_s is not None and perf.image_s is not None:
            self._click_perf = None

    def _show_every_browse_frame(self) -> bool:
        """Every frame of the shown Browse result where All frames applies; no paint of its own, and earlier results'
        curves stay (maintainer: "overlay/waterfall mode should alway overlay. even when all frames is toggled")."""
        if not ScatteringWorkspace._all_frames_applies(self):
            return False
        navigation = self._context_controller.navigation
        if not navigation.frames or not self._context_controller.select_navigation(
                navigation.current, navigation.frames):
            return False
        # An accepted result choice supersedes an earlier debounced frame gesture, including when the
        # result is reselected in place. A refused selection must leave pending intent untouched.
        self._shell.browser.cancel_pending_frame_selection()
        return True

    def _select_frames(self, command: ShellCommand) -> None:
        frame = command.frame
        frames = command.frames
        if (
            frame is not None
            and not self._context_controller.owns_frame(frame)
        ):
            return
        if any(
            not self._context_controller.owns_frame(candidate)
            for candidate in frames
        ):
            return
        selection = getattr(self._context_controller, "selection", None)
        if selection is not None and selection.kind is ContextKind.VIEWER_1D:
            if frame is None or not any(
                    frame is item for item in self._context_controller.navigation.frames):
                return
            frames = _linearized_frame_selection(
                self._context_controller.navigation,
                command,
            )
            if self._context_controller.select_viewer_1d(frame, frames):
                self._refresh_shell()
            return
        if selection is not None and selection.kind is ContextKind.VIEWER_2D:
            if frame is None:
                return
            current = self._context_controller.navigation.current
            if (current is not frame
                    and self._context_controller.viewer_2d_frame is not None
                    and not self._clear_viewer_2d_renderer(preserve_navigation=True)):
                return
            self._context_controller.select_viewer_2d_frame(
                frame.local_frame_label)
            self._ensure_timer()
            return
        if command.kind is ShellCommandKind.SELECT_BROWSER_FRAMES:
            frames = _linearized_frame_selection(
                self._context_controller.navigation,
                command,
            )
        if not self._context_controller.select_navigation(
            frame, frames
        ):
            return
        navigation = self._context_controller.navigation
        latest = (
            navigation.frames[-1]
            if navigation.frames
            else None
        )
        if frame is not None and frame is not latest:
            self._processed_browser.set_auto_last(False)
        if (ScatteringWorkspace._all_frames_applies(self)
                and {id(item) for item in navigation.selected} != {id(item) for item in navigation.frames}):
            # A frame left out (Ctrl-click, Shift-click, a plain click in Single) turns All frames off; an Overlay or
            # Waterfall visit keeps every frame drawn.
            self._processed_browser.set_all_frames(False)
        handoff = self._processed_browser.terminal_handoff
        request = None if handoff is None else handoff.request
        terminal_artifact = (
            None if handoff is None else handoff.source_artifact
        )
        current = navigation.current
        selected = navigation.selected
        if (
            request is not None
            and terminal_artifact is not None
            and type(handoff.run_identity) is RunIdentity
            and current is not None
            and current.run_identity is handoff.run_identity
            and current.artifact == terminal_artifact
            and all(
                candidate.run_identity is handoff.run_identity
                and candidate.artifact == terminal_artifact
                for candidate in selected
            )
        ):
            # Preserve an explicit acquisition-frame choice made while the
            # clean terminal artifact is loading.  Browse settlement maps the
            # accepted labels onto the authenticated persisted context.
            self._processed_browser.update_terminal_selection(
                request,
                run_identity=handoff.run_identity,
                source_artifact=terminal_artifact,
                current_label=current.local_frame_label,
                selected_labels=tuple(
                    candidate.local_frame_label for candidate in selected
                ),
            )
        self._refresh_shell()
        self._ensure_timer()

    def _drain_executor(self) -> None:
        if self._closing or self._closed:
            return
        # Cache borrow debt is page-owned, not selected-context-owned.  Settle
        # it before draining any event that could replace Browse with an
        # acquisition context.
        pending_average_reload = (
            self._processed_browser.pending_average_reload is not None
        )
        if not self._settle_browse_1d_before_drain():
            return
        successor = self._processed_browser.pending_reintegrate_successor
        if (
            successor is not None
            and successor.phase is ReintegrateSuccessorPhase.PENDING
        ):
            self._begin_pending_reintegrate_successor(successor)
        pending_average_reload_changed = bool(
            pending_average_reload
            and self._processed_browser.pending_average_reload is None
        )
        defer_terminal_science = False
        terminal_science_complete = False
        reuse_terminal_science = False
        hold_batch_terminal_science = False
        browse_presentation_ready: TerminalBrowsePresentation | None = None
        changed = self._poll_admission()
        poll_viewer_1d = getattr(self._context_controller, "poll_viewer_1d", None)
        if poll_viewer_1d is not None and poll_viewer_1d():
            changed = True
        if self._context_controller.poll_viewer_2d():
            changed = True
        if self._pending_viewer_2d_path is not None:
            self._open_viewer_2d_path(self._pending_viewer_2d_path)
            changed = True
        if self._context_controller.poll_browse_preview():
            changed = True
        if self._context_controller.browse_pending:
            successor_owner = self._reintegrate_successor_owner_for_poll()
            successor_adoption = (
                self._processed_browser.pending_reintegrate_successor
            )
            handoff = self._processed_browser.terminal_handoff
            terminal_request = (
                None if handoff is None else handoff.request
            )
            poll_started = (
                None
                if terminal_request is None
                else self._processed_browser.begin_poll_timing(
                    terminal_request
                )
            )
            try:
                outcome = self._context_controller.poll_browse(
                    reintegrate_successor_owner=successor_owner,
                )
            except Exception as error:
                self._error_notice("Browse failed", error)
                outcome = None
            finally:
                if terminal_request is not None:
                    self._processed_browser.finish_poll_timing(
                        terminal_request, poll_started
                    )
            if type(outcome) is BrowseLoadOutcome and outcome.status in {
                    BrowseLoadStatus.UNCHANGED, BrowseLoadStatus.CHANGED}:
                ScatteringWorkspace._finish_recheck(self, outcome)
                outcome = None
                changed = True
            if outcome is not None:
                load_outcome = (
                    outcome if type(outcome) is BrowseLoadOutcome else None
                )
                successor_settled = bool(
                    load_outcome is not None
                    and type(successor_adoption)
                    is ReintegrateSuccessorAdoption
                    and self._settle_reintegrate_successor_browse(
                        load_outcome, successor_adoption,
                    )
                )
                settle_started = (
                    None
                    if terminal_request is None
                    else self._processed_browser.begin_settle_timing(
                        terminal_request
                    )
                )
                reuse_terminal_science = (
                    False
                    if successor_settled
                    else self._settle_terminal_browse(outcome)
                )
                if (
                    terminal_request is not None
                    and load_outcome is not None
                ):
                    self._processed_browser.finish_settle_timing(
                        terminal_request,
                        settle_started,
                        load_outcome,
                    )
                presentation = self._processed_browser.terminal_presentation
                if (
                    load_outcome is not None
                    and load_outcome.status is BrowseLoadStatus.READY
                    and presentation is not None
                    and presentation.request is load_outcome.request
                    and self._processed_terminal_presentation_is_current(
                        presentation
                    )
                ):
                    browse_presentation_ready = presentation
                changed = True
                if not successor_settled:
                    detail = getattr(outcome, "detail", "")
                    # A cancelled open settling while a click is kept leaves that click's waiting notice up.
                    if (detail or self._deferred_browse_reopen is None) and (
                            detail or not self._progress.terminal or not self._notice_text):
                        self._notice(detail)
                perf = self._click_perf
                if load_outcome is not None and perf is not None and load_outcome.request is perf.request:
                    if load_outcome.status is BrowseLoadStatus.READY and type(load_outcome.timing) is BrowseLoadTiming:
                        perf.worker = load_outcome.timing
                    else:
                        self._click_perf = None
                if load_outcome is not None and load_outcome.request is self._all_frames_open:
                    self._all_frames_open = None
                    if load_outcome.status is BrowseLoadStatus.READY and not successor_settled:
                        ScatteringWorkspace._show_every_browse_frame(self)
                    ScatteringWorkspace._restore_rechecked_frame(
                        self, load_outcome.request,
                        load_outcome.status is BrowseLoadStatus.READY and not successor_settled,
                    )
                current = self._context_controller.navigation.current
                if current is not None and (terminal_request is not None or successor_settled
                                            or self._browse_follow_directory == self._processed_browser.directory):
                    self._follow_processed_artifact(current)
            if self._retire_cancelled_reintegrate_successor():
                changed = True
        if self._retire_lost_reintegrate_successor():
            changed = True
        perf = self._click_perf
        if perf is not None and not self._context_controller.owns_browse_request(perf.request):
            self._click_perf = None
        handoff = self._processed_browser.terminal_handoff
        if (
            handoff is not None
            and not self._context_controller.owns_browse_request(
                handoff.request
            )
        ):
            self._processed_browser.retire_terminal(handoff.request)
            changed = True
        presentation = self._processed_browser.terminal_presentation
        if (
            presentation is not None
            and not self._processed_terminal_presentation_is_current(
                presentation
            )
        ):
            self._processed_browser.retire_terminal(
                presentation.request
            )
            changed = True
        if self._replay_browse_reopen():
            changed = True

        force_scientific = changed
        frame_presentation_changed = False
        controls_refresh = pending_average_reload_changed

        executor = self._run_executor
        events: tuple[StandardRunEvent, ...] = ()
        waterfall_was_active = False
        if executor is not None:
            scientific_view = self._shell.scientific
            rendered_trace_count = scientific_view.trace_row_count
            if self._retain_outgoing_display:
                pass
            elif self._scientific_repaint_pending:
                self._waterfall_candidate_count = max(
                    self._waterfall_candidate_count,
                    rendered_trace_count,
                )
            else:
                self._waterfall_candidate_count = rendered_trace_count
            waterfall_was_active = scientific_view.bottom_waterfall_active
            try:
                candidate = executor.drain_events()
            except Exception as error:
                self._error_notice(
                    "Standard event drain failed", error
                )
                candidate = ()
            self._sync_metadata_question(executor)
            if (self._failed_cleanup_pending()
                    and time.monotonic() - self._failed_cleanup_retried_at >= _FAILED_CLEANUP_RETRY_S
                    and (settled := self._settle_failed_cleanup())):
                self._notice("Standard cleanup finished." if settled is True else settled)
                changed = True
            if type(candidate) is tuple:
                events = candidate
            else:
                self._notice(
                    "Standard event drain returned an invalid result."
                )
        hold = self._terminal_hold
        if hold is not None:
            held, undrawn, began, drawn_at = hold
            now, remaining = time.monotonic(), len(self._undrawn_elsewhere(held[0]))
            drawn_at = now if remaining < undrawn else drawn_at
            if remaining and now - drawn_at < _TERMINAL_PAINT_STALL_S and now - began < _TERMINAL_PAINT_HOLD_S:
                self._terminal_hold = (held, remaining, began, drawn_at)
                changed = force_scientific = True
            else:  # all drawn or refused, nothing more drawn for a while, or the ceiling: the Run ends now
                self._terminal_hold, self._terminal_released = None, held[0]
                events = (*held, *events)
        for event_index, event in enumerate(events):
            expected = (
                self._context_controller.run_identity
                or self._lifecycle.active_run_identity
                or self._lifecycle.attempt_run_identity
            )
            if (
                expected is None
                or not standard_event_is_valid(event, expected)
            ):
                continue
            if event.kind is StandardEventKind.DISCOVERY:
                self._record_artifact_progress(event)
                self._progress = ProgressProjection(
                    event.completed,
                    event.total,
                    event.detail,
                    tuple(self._artifact_progress.values()),
                    _directory_file_progress(event),
                )
                self._queue_live_source_refresh(event)
                changed = True
                continue
            if event.kind is StandardEventKind.CONTEXT_READY:
                if (self._context_controller.viewer_2d_owned or
                        getattr(self._context_controller, "viewer_1d_owned", False)):
                    continue
                try:
                    self._context_controller.adopt_acquisition(
                        event.run_identity
                    )
                    self._show_launch_notice(event)
                    changed = True
                    force_scientific = True
                except Exception as error:
                    self._error_notice(
                        "Acquisition context refused", error
                    )
                continue
            if (
                event.kind is StandardEventKind.FRAME_READY
                and event.navigation_delta is not None
            ):
                paced = self._presentation_pacing_active(event.run_identity)
                if self._context_controller.accept_navigation(
                    event.navigation_delta,
                    plot_mode=self._preferences.plot_mode,
                    follow_latest=(
                        False if paced else self._processed_browser.auto_last
                    ),
                ):
                    frame = event.navigation_delta.appended
                    first_paced_frame = paced and not self._run_frame_seen
                    self._run_frame_seen = True
                    self._record_artifact_progress(event)
                    self._progress = ProgressProjection(
                        event.completed,
                        event.total,
                        event.detail,
                        tuple(self._artifact_progress.values()),
                        _directory_file_progress(event),
                    )
                    if self._batch_terminal.record_frame(event, frame):
                        # Batch owns the accepted publication internally, but
                        # FRAME_READY is never a GUI projection boundary.  In
                        # particular, do not publish a transient browser row or
                        # wake a shell/status reconciliation for this prefix.
                        continue
                    self._processed_browser.set_transient_frame(frame)
                    prior_waterfall_candidate_count = (
                        self._waterfall_candidate_count
                    )
                    self._waterfall_candidate_count += 1
                    waterfall_boundary_crossed = (
                        not waterfall_was_active
                        and not waterfall_should_be_active(
                            self._preferences.plot_mode,
                            prior_waterfall_candidate_count,
                            was_active=False,
                        )
                        and waterfall_should_be_active(
                            self._preferences.plot_mode,
                            self._waterfall_candidate_count,
                            was_active=False,
                        )
                    )
                    if first_paced_frame:
                        force_scientific = True
                        navigation = self._context_controller.navigation
                        already_selected = (
                            navigation.current is frame
                            and len(navigation.selected) == 1
                            and navigation.selected[0] is frame
                        )
                        changed = (
                            already_selected
                            or self._select_presentation_target(
                                event.run_identity, frame,
                            )
                            or changed
                        )
                    elif paced:
                        self._queue_presentation_target(
                            event.run_identity, frame,
                        )
                    else:
                        changed = True
                        frame_presentation_changed = True
                        force_scientific = (
                            waterfall_boundary_crossed
                            or force_scientific
                        )
                    self._follow_processed_artifact(frame)
                continue
            if event.kind is StandardEventKind.DISPLAY_READY:
                handled, became_ready = self._consume_batch_display(event)
                if handled:
                    if became_ready:
                        changed = True
                        force_scientific = True
                    continue
                payload = self._context_controller.qualify_display_event(
                    event
                )
                if payload is not None:
                    self._consume_native_plot_axis_transition(
                        event.run_identity
                    )
                    changed = True
                    force_scientific = True
                continue
            if event.kind in {
                StandardEventKind.FINISHED,
                StandardEventKind.STOPPED,
                StandardEventKind.FAILED,
            }:
                force_scientific = True
                if self._hold_terminal_for_paint(event, events[event_index:]):
                    changed = True
                    break
                was_batch = self._batch_terminal.active
                if was_batch:
                    self._advance_batch_terminal(event)
                else:
                    ScatteringWorkspace._flush_presentation_target(self)
                    self._retain_outgoing_display = False
                batch_owner = self._batch_terminal.presentation
                terminal_navigation = self._context_controller.navigation
                batch_notice = (
                    self._notice_text
                    if was_batch
                    and batch_owner is not None
                    and batch_owner.frame is None
                    else ""
                )
                self._accept_terminal_event(event)
                opened_xye = self._begin_terminal_xye_viewer(
                    event, current=terminal_navigation.current,
                )
                defer_terminal_science = (
                    not opened_xye and self._begin_terminal_browse(
                        event,
                        was_batch=was_batch,
                        current=terminal_navigation.current,
                        selected=terminal_navigation.selected,
                    )
                )
                # A terminal Browse is still this run's first possible paint.
                # Keep its axis receipt bound until that exact read settles.
                if not defer_terminal_science and (
                    not was_batch
                    or event.kind is not StandardEventKind.FINISHED
                    or event.cleanup_status is not CleanupStatus.CLEANED
                    or batch_owner is None
                    or batch_owner.run_identity is not event.run_identity
                    or batch_owner.frame is None
                ):
                    self._release_native_plot_axis_transition_for_retry(
                        event.run_identity
                    )
                handoff = self._processed_browser.terminal_handoff
                terminal_science_complete = (
                    defer_terminal_science
                    and handoff is not None
                    and self._terminal_scientific_matches(
                        handoff, terminal_navigation,
                    )
                )
                if batch_notice and not opened_xye:
                    self._notice(batch_notice)
                self._retry_deferred_gi_motor_default()
                # The writer publishes its atomic final path before emitting
                # the terminal event.  Re-enumerate here so a non-batch run
                # whose FRAME_READY preceded that rename becomes visible.
                catalog_request = self._request_browser_catalog()
                self._processed_browser.mark_transient_catalog_barrier(
                    catalog_request
                )
                self._run_frame_seen = False
                changed = True

        operations = getattr(self, "_workspace_operations", None)
        operation_identity = (
            None
            if operations is None
            else operations.current_identity
        )
        if operation_identity is not None:
            ScatteringWorkspace._observe_operation_stamp(self)
            update = operations.poll(operation_identity)
            if update is not None:
                if self._consume_authored_asset_update(update):
                    operation_refresh = WorkspaceRefreshEffect.NONE
                else:
                    operation_refresh = self._consume_reintegrate_update(
                        update
                    )
                    if operation_refresh is WorkspaceRefreshEffect.NONE:
                        if self._consume_background_update(update):
                            operation_refresh = WorkspaceRefreshEffect.FULL
                        else:
                            operation_refresh = (
                                self._consume_average_update(update)
                            )
                if operation_refresh is WorkspaceRefreshEffect.CONTROLS:
                    controls_refresh = True
                elif operation_refresh is WorkspaceRefreshEffect.FULL:
                    changed = True
                    force_scientific = True
            elif operation_identity is self._background_identity and not operations.owned:
                self._background_identity = None; self._notice("Display background failed before terminal publication."); changed = True; force_scientific = True
            elif (operation_identity is self._authored_assets.operation_identity
                    and not operations.owned):
                self._apply_authored_asset_transition(
                    self._authored_assets.operation_lost(operation_identity)
                )
            elif not operations.owned:
                transition = operations.consume_lost_owner(
                    operation_identity
                )
                if transition.average_reload is not None:
                    self._processed_browser.adopt_reload(
                        transition.average_reload
                    )
                if transition.notice:
                    self._notice(transition.notice)
                if transition.effect is WorkspaceRefreshEffect.CONTROLS:
                    controls_refresh = True
                elif transition.effect is WorkspaceRefreshEffect.FULL:
                    changed = True
                    force_scientific = True

        analysis_slot = getattr(self, "_analysis_slot", None)
        analysis_identity = (
            None
            if analysis_slot is None
            else analysis_slot.current_identity
        )
        if analysis_identity is not None:
            ScatteringWorkspace._observe_operation_stamp(self)
            update = analysis_slot.poll(analysis_identity)
            if update is not None:
                analysis_refresh = self._consume_analysis_update(update)
                if analysis_refresh is WorkspaceRefreshEffect.CONTROLS:
                    controls_refresh = True
                elif analysis_refresh is WorkspaceRefreshEffect.FULL:
                    changed = True
                    force_scientific = True
            elif (
                self._metadata_operations.active_identity
                is analysis_identity
                and not analysis_slot.owned
            ):
                process = self._metadata_operations.lost(
                    analysis_identity
                )
                if process is not None:
                    message = (
                        "Analysis failed before terminal publication."
                    )
                    self._notice(message)
                    if self._finish_metadata_refresh(
                        process.request.dialog, message,
                    ) is WorkspaceRefreshEffect.CONTROLS:
                        controls_refresh = True
            elif (
                analysis_identity is self._analysis_identity
                and not analysis_slot.owned
            ):
                fit_kind = self._analysis_kind
                self._analysis_identity = None
                self._analysis_kind = None
                self._analysis_target = None
                self._analysis_generation = None
                self._analysis_anchor = None
                self._analysis_request = None
                self._analysis_fingerprint = ""
                if fit_kind in {"peak", "phase"}:
                    self._sync_fit_frames(fit_kind)
                if self._scan_roi_dialog is not None: self._scan_roi_dialog.set_analysis_busy()
                message = "Analysis failed before terminal publication."
                self._notice(message)
                changed = True
                force_scientific = True

        deferred_refresh = self._dispatch_deferred_metadata()
        self._dispatch_roi_preview()
        if deferred_refresh is WorkspaceRefreshEffect.CONTROLS:
            controls_refresh = True
        elif deferred_refresh is WorkspaceRefreshEffect.FULL:
            changed = True
            force_scientific = True

        advanced_presentation = (
            ScatteringWorkspace._advance_presentation_target(self)
        )
        if advanced_presentation:
            changed = True
            frame_presentation_changed = True
        if self._scientific_repaint_pending:
            last_plot = self._last_live_plot_at
            if (
                last_plot is None
                or time.monotonic() - last_plot
                >= self._live_plot_interval_ms / 1000.0
            ):
                changed = True
                force_scientific = True
        if controls_refresh and not changed:
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )
        batch_ready = self._batch_ready_to_paint()
        if changed and batch_ready is not None:
            self._scientific_repaint_pending = False
            painted = self._paint_batch_terminal(batch_ready)
            if not painted:
                self._refresh_event_shell(
                    preserve_scientific=True,
                    skip_scientific_projection=True,
                    suppress_detector_demand=True,
                )
            # _paint_batch_terminal owns the one permitted scientific refresh;
            # the outer drain must never follow it with a second projection.
            changed = False
        hold_batch_terminal_science = bool(
            self._batch_terminal.active
            and self._batch_ready_to_paint() is None
        )
        if changed:
            handoff = self._processed_browser.terminal_handoff
            hold_complete_terminal_science = (
                terminal_science_complete
                or handoff is not None
                and self._context_controller.owns_browse_request(
                    handoff.request
                )
                and self._terminal_scientific_matches(
                    handoff, self._context_controller.navigation,
                )
            )
            preserve_scientific = (
                hold_batch_terminal_science
                or defer_terminal_science
                or reuse_terminal_science
                or hold_complete_terminal_science
            )
            last_plot = self._last_live_plot_at
            if (
                not preserve_scientific
                and
                frame_presentation_changed
                and not force_scientific
                and self._live_plot_interval_ms
                > _LIVE_EVENT_DRAIN_INTERVAL_MS
                and last_plot is not None
                and time.monotonic() - last_plot
                < self._live_plot_interval_ms / 1000.0
            ):
                preserve_scientific = True
            if preserve_scientific:
                if hold_batch_terminal_science:
                    self._scientific_repaint_pending = False
                    self._refresh_event_shell(
                        preserve_scientific=True,
                        skip_scientific_projection=True,
                        suppress_detector_demand=True,
                    )
                elif reuse_terminal_science:
                    presentation = browse_presentation_ready
                    paint = (
                        None
                        if presentation is None
                        else self._begin_processed_terminal_paint(
                            presentation,
                            reuse_science=True,
                        )
                    )
                    prior_revision = self._shell_revision
                    self._refresh_event_shell(
                        preserve_scientific=True,
                        skip_scientific_projection=True,
                        rebind_scientific_navigation=True,
                        terminal_paint=paint,
                    )
                    if paint is not None:
                        self._complete_processed_terminal_paint(
                            paint,
                            applied=self._shell_revision > prior_revision,
                        )
                else:
                    self._scientific_repaint_pending = not (
                        defer_terminal_science
                        and terminal_science_complete
                        or hold_complete_terminal_science
                    )
                    self._refresh_event_shell(
                        preserve_scientific=True,
                        skip_scientific_projection=True,
                    )
            else:
                presentation_owner = browse_presentation_ready
                if presentation_owner is None:
                    candidate_owner = (
                        self._processed_browser.terminal_presentation
                    )
                    if (
                        candidate_owner is not None
                        and self._processed_terminal_presentation_is_current(
                            candidate_owner
                        )
                    ):
                        presentation_owner = candidate_owner
                paint = (
                    None
                    if presentation_owner is None
                    else self._begin_processed_terminal_paint(
                        presentation_owner,
                        reuse_science=False,
                    )
                )
                prior_revision = self._shell_revision
                self._refresh_event_shell(terminal_paint=paint)
                if paint is not None:
                    self._complete_processed_terminal_paint(
                        paint,
                        applied=self._shell_revision > prior_revision,
                    )
        self._advance_authored_asset_confirmation()
        if not self._polling_needed():
            self._run_timer.stop()

    def _accept_terminal_event(
        self, event: StandardRunEvent
    ) -> None:
        identity = event.run_identity
        failure_already_presented = (
            self._progress.terminal and self._lifecycle.phase is RunPhase.FAILED
        )
        self._clear_live_source_refresh()
        stop_was_requested = (
            self._lifecycle.phase is RunPhase.STOPPING
        )
        self._record_artifact_progress(event)
        timing = self._terminal_timing_with_gui_refresh(
            event.terminal_timing,
            identity,
        )
        self._quartile_refresh_identity = None
        terminal_state = (
            "Failed"
            if event.kind is StandardEventKind.FAILED
            else "Stopped"
            if event.kind is StandardEventKind.STOPPED
            else "Complete"
        )
        frame_label = "Frame" if event.completed == 1 else "Frames"
        terminal_detail = (
            f"{terminal_state} · {event.completed} {frame_label}{new_frames_note(event.frames_new)} · "
            f"{timing.elapsed_seconds:.2f} s"
            if timing is not None
            else event.detail
        )
        self._progress = ProgressProjection(
            event.completed,
            event.total,
            terminal_detail,
            tuple(self._artifact_progress.values()),
            _directory_file_progress(event),
            terminal=True,
            terminal_timing=timing,
        )
        failed = event.kind is StandardEventKind.FAILED
        if failed or event.cleanup_status is not CleanupStatus.CLEANED:
            if self._lifecycle.active_run_identity is identity:
                self._lifecycle.fatal(FatalExecution(identity))
            if (
                event.cleanup_status is CleanupStatus.CLEANED
                and self._pipeline is not None
            ):
                self._pipeline.owners_closed(OwnersClosed(identity))
            self._notice(
                event.detail
                or (
                    "Standard execution failed."
                    if failed
                    else "Standard cleanup remains pending."
                )
            )
            primary = event.primary
            if failed and not failure_already_presented:
                energy_refused = primary is not None and (
                    primary.type_module, primary.type_qualname
                ) == (EnergyScanRefused.__module__, EnergyScanRefused.__qualname__)
                self._open_warning(
                    "Energy scan not processed" if energy_refused else "Run failed",
                    (primary.message if primary is not None else self._notice_text)
                    + ("\n\nSkipped before the failure:\n" + "\n".join(event.warnings)
                       if event.warnings else ""),
                )
            return
        ended = self._lifecycle.execution_ended(
            ExecutionEnded(identity)
        )
        if ended.phase is RunPhase.FINALIZING:
            self._lifecycle.durable_final(DurableFinal(identity))
        self._notice(
            "Standard run stopped."
            if (
                event.kind is StandardEventKind.STOPPED
                or stop_was_requested
            )
            else event.summary  # the Run's advisory summary (the specular check), else nothing
        )
        notes = []
        if event.warnings:
            # Keep remedies tied to the kind of output that was skipped: a terminal scan failure can be retried,
            # while an Append refusal can be reprocessed with Replace.
            remedies = []
            if any(warning.startswith("Skipped ") for warning in event.warnings):
                remedies.append("The listed scans could not be processed in this Run; run again to retry.")
            if any(warning.startswith("Append skipped ") for warning in event.warnings):
                remedies.append("The listed scans were skipped; their existing results were left unchanged. "
                                "Use Replace to reprocess them.")
            notes.append("\n\n".join((*event.warnings, *remedies)))
        if event.rebuilt:
            # ... and reduces one whose processed images changed on disk again whole, into the same output.
            notes.append(
                "\n\n".join(event.rebuilt)
                + "\n\nThese scans' processed images changed on disk since they were reduced, so each was "
                  "reduced again whole and its output replaced."
            )
        if notes:
            self._open_warning(
                "Scans skipped" if not event.rebuilt
                else "Scans reprocessed" if not event.warnings else "Scans skipped and reprocessed",
                "\n\n".join(notes),
            )

    def _processed_terminal_presentation_is_current(
        self, presentation: TerminalBrowsePresentation,
    ) -> bool:
        try:
            captured = self._context_controller.capture_loaded_browse(
                presentation.request
            )
        except BaseException:
            captured = None
        return self._processed_browser.terminal_presentation_is_current(
            presentation,
            captured,
            owns_request=self._context_controller.owns_browse_request(
                presentation.request
            ),
        )

    def _begin_terminal_xye_viewer(
        self,
        event: StandardRunEvent,
        *,
        current: DisplayFrameKey | None,
    ) -> bool:
        """Show a completed XYE Run's terminal curve and its output folder."""

        controller = self._context_controller
        acquisition = controller.acquisition_context
        if (
            event.kind is not StandardEventKind.FINISHED
            or event.cleanup_status is not CleanupStatus.CLEANED
            or self._lifecycle.phase is not RunPhase.IDLE
            or controller.run_identity is not event.run_identity
            or acquisition is None
            or type(acquisition.run_configuration) is not FrozenRunConfiguration
            or acquisition.run_configuration.processing_mode != "Int 1D (XYE)"
        ):
            return False
        frame = current
        if (frame is None or frame.run_identity is not event.run_identity
                or frame.artifact not in event.artifacts):
            frame = next((item for item in reversed(controller.frame_keys)
                          if item.run_identity is event.run_identity
                          and item.artifact in event.artifacts), None)
        if frame is None:
            return False
        # The event artifacts are planned NeXus slots, not written files in
        # XYE-only mode. Match TransactionalXYESink's output family/index naming for
        # the terminal row; the other generated files remain folder-browsable.
        # Do not turn completion into a multi-file Viewer admission/overlay.
        # The family is the one the Run's planned output was named with, carried
        # on the terminal event: a renamed container's scan keeps its own name
        # (Codex N-978a0cde FLAT-R2).
        family = dict(event.artifact_families).get(frame.artifact)
        if family is None:
            return False
        plan = native_int_reduction_plan(acquisition.run_configuration)
        prefix = xye_prefix_for_unit(plan.integration_1d.unit)
        current_path = str(Path(frame.artifact).parent / family /
                           f"{prefix}_{family}_{frame.local_frame_label:04d}.xye")
        # This viewer handoff replaces the terminal batch paint itself.
        self._retire_batch_presentation(force=True)
        self._set_browser_directory(str(Path(current_path).parent), explicit=False)
        self._open_viewer_1d_paths((current_path,), current_path=current_path)
        self._notice(f"Completed {event.completed} XYE files · showing {Path(current_path).name}")
        return True

    def _begin_terminal_browse(
        self,
        event: StandardRunEvent,
        *,
        was_batch: bool,
        current: DisplayFrameKey | None,
        selected: tuple[DisplayFrameKey, ...],
    ) -> bool:
        """Load a clean run's exact published artifact through Browse.

        Reintegration deliberately accepts only a stable authenticated Browse
        context.  A finished run or a stopped run's saved prefix can follow
        the existing asynchronous BrowseLoader without a redundant browser
        click or a weaker external-tool/reintegration qualification.
        """

        controller = self._context_controller
        acquisition = controller.acquisition_context
        selection = controller.selection
        artifact = event.artifact
        run_identity = event.run_identity
        if (
            was_batch
            or event.kind not in {StandardEventKind.FINISHED, StandardEventKind.STOPPED}
            or event.kind is StandardEventKind.STOPPED
            and (event.artifact_completed <= 0 or artifact not in event.artifacts)
            or event.cleanup_status is not CleanupStatus.CLEANED
            or self._lifecycle.phase is not RunPhase.IDLE
            or type(artifact) is not str
            or not artifact
            or acquisition is None
            or type(run_identity) is not RunIdentity
            or controller.run_identity is not run_identity
            or selection is None
            or selection.kind is not ContextKind.ACQUISITION
            or not selection.names(acquisition)
            or type(acquisition.run_configuration)
            is not FrozenRunConfiguration
            or acquisition.run_configuration.processing_mode
            == "Int 1D (XYE)"
            or current is not None
            and current.run_identity is not run_identity
            or any(
                frame.run_identity is not run_identity
                for frame in selected
            )
        ):
            return False
        timing_start = self._processed_browser.begin_terminal_timing(
            enabled=_browse_perf_enabled()
        )
        try:
            if not self._release_browse_1d_debt():
                self._processed_browser.retire_terminal_timing(timing_start)
                return False
            commit_identity = event.terminal_commit_identity
            source_root = acquisition.run_configuration.project_root or None
            request = (
                controller.begin_browse(
                    artifact,
                    source_root=source_root,
                )
                if commit_identity is None
                else controller.begin_browse(
                    artifact,
                    terminal_commit_identity=commit_identity,
                    source_root=source_root,
                )
            )
        except RuntimeError:
            self._processed_browser.retire_terminal_timing(timing_start)
            # The published artifact remains available in the browser.  A
            # transient viewer/cleanup owner must not turn a clean Run terminal
            # into a failure or bypass Browse's normal lifecycle checks.
            return False
        except BaseException:
            self._processed_browser.retire_terminal_timing(timing_start)
            raise
        # Browse owns the resolved absolute source path, while the output
        # contract deliberately preserves an explicit target's spelling.
        # Retain both exact identities so acquisition-frame choices made while
        # Browse is pending compare against their original artifact spelling.
        handoff = self._processed_browser.begin_terminal_handoff(
            request,
            run_identity,
            artifact,
            (
                current.local_frame_label
                if current is not None and current.artifact == artifact
                else None
            ),
            tuple(
                frame.local_frame_label
                for frame in selected
                if frame.artifact == artifact
            ),
            request.terminal_commit_identity,
            timing_start=timing_start,
        )
        if handoff is None:
            self._processed_browser.retire_terminal_timing(timing_start)
            return False
        self._ensure_timer()
        return True

    def _terminal_scientific_matches(
        self,
        handoff: TerminalBrowseHandoff,
        navigation: FrameNavigationProjection,
    ) -> bool:
        """Whether terminal Browse can reuse the exact painted science."""

        preferences = self._preferences
        view = self._shell.scientific
        scientific = self._last_scientific_projection
        current = navigation.current
        painted_current = view.navigation_current_key
        run_identity = handoff.run_identity
        scientific_frames = (
            ()
            if scientific is None
            else (
                *((scientific.heavy.frame,)
                  if scientific.heavy is not None else ()),
                *(trace.frame for trace in scientific.traces),
                *scientific.heavy_available,
            )
        )
        if (
            type(run_identity) is not RunIdentity
            or self._context_controller.run_identity is not run_identity
            or self._context_controller.acquisition_context is None
            or preferences.plot_mode not in {"Single", "Overlay", "Waterfall"}
            or preferences.slice_enabled
            or preferences.slice_pins
            or preferences.norm_channel.strip()
            not in {"", "None", "Norm Channel"}
            or self._background_owner.active_key is not None
            or scientific is None
            or scientific.plot_mode != preferences.plot_mode
            or scientific.plot_options != preferences.plot_options
            or scientific.slice_pins
            or scientific.pinned_traces
            or view.presentation_plot_mode != preferences.plot_mode
            or current is None
            or painted_current is None
        ):
            return False
        artifact = handoff.request.source_path
        canonical_by_artifact = {
            handoff.source_artifact: artifact,
            artifact: artifact,
        }
        compared_frames = (
            current,
            painted_current,
            *navigation.frames,
            *view.navigation_frame_keys,
            *view.navigation_selected_keys,
            *navigation.selected,
            *view.trace_history_keys,
            *view.heavy_available_keys,
            *scientific_frames,
        )
        if any(
            type(frame) is not DisplayFrameKey
            or frame.run_identity is not run_identity
            or frame.artifact not in canonical_by_artifact
            for frame in compared_frames
        ):
            return False
        local_frames = tuple(
            frame
            for frame in navigation.frames
            if _terminal_frame_signature(
                frame, canonical_by_artifact,
            )[0] == artifact
        )
        waterfall_exact = True
        if view.bottom_waterfall_active:
            options = scientific.plot_options
            expected_waterfall = view.trace_history_keys[
                options.waterfall_start - 1:
                options.waterfall_stop or None:
                options.waterfall_step
            ]
            painted_waterfall = view.waterfall_source_frame_keys
            waterfall_exact = (
                len(painted_waterfall) == len(expected_waterfall)
                and all(
                    painted is expected
                    for painted, expected in zip(
                        painted_waterfall,
                        expected_waterfall,
                        strict=True,
                    )
                )
            )
        matches = (
            waterfall_exact
            and _terminal_frame_signature(
                current, canonical_by_artifact,
            )[0] == artifact
            and _terminal_frame_signature(
                painted_current, canonical_by_artifact,
            )
            == _terminal_frame_signature(current, canonical_by_artifact)
            and tuple(
                _terminal_frame_signature(frame, canonical_by_artifact)
                for frame in view.navigation_frame_keys
            )
            == tuple(
                _terminal_frame_signature(frame, canonical_by_artifact)
                for frame in local_frames
            )
            and tuple(
                _terminal_frame_signature(frame, canonical_by_artifact)
                for frame in view.navigation_selected_keys
            )
            == tuple(
                _terminal_frame_signature(frame, canonical_by_artifact)
                for frame in navigation.selected
            )
            and tuple(
                _terminal_frame_signature(frame, canonical_by_artifact)
                for frame in view.trace_history_keys
            )
            == tuple(
                _terminal_frame_signature(frame, canonical_by_artifact)
                for frame in navigation.selected
            )
        )
        if not matches or preferences.plot_mode != "Single":
            return matches
        current_signature = _terminal_frame_signature(
            current, canonical_by_artifact,
        )
        return (
            len(navigation.selected) == 1
            and navigation.selected[0] is current
            and len(view.navigation_selected_keys) == 1
            and view.navigation_selected_keys[0] is painted_current
            and len(view.trace_history_keys) == 1
            and view.trace_history_keys[0] is painted_current
            and len(scientific.traces) == 1
            and scientific.traces[0].frame is painted_current
            and scientific.heavy is not None
            and scientific.heavy.frame is painted_current
            and any(
                frame is painted_current
                for frame in view.heavy_available_keys
            )
            and any(
                frame is painted_current
                for frame in scientific.heavy_available
            )
            and _terminal_frame_signature(
                painted_current, canonical_by_artifact,
            ) == current_signature
        )

    def _rebind_last_scientific_projection(
        self,
        authorization: TerminalRebindAuthorization,
    ) -> bool:
        scientific = self._last_scientific_projection
        if (
            scientific is None
            or type(authorization) is not TerminalRebindAuthorization
        ):
            return False
        navigation = authorization.browse_navigation
        source_by_id = {
            id(old): new for old, new in authorization.frame_pairs
        }
        scientific_frames = (
            *((scientific.heavy.frame,) if scientific.heavy is not None else ()),
            *(trace.frame for trace in scientific.traces),
            *scientific.heavy_available,
        )
        if any(
            type(frame) is not DisplayFrameKey
            or source_by_id.get(id(frame)) is None
            for frame in scientific_frames
        ):
            return False
        heavy_frame = (
            None
            if scientific.heavy is None
            else source_by_id.get(id(scientific.heavy.frame))
        )
        trace_frames = tuple(
            source_by_id.get(id(trace.frame)) for trace in scientific.traces
        )
        available = tuple(
            source_by_id.get(id(frame)) for frame in scientific.heavy_available
        )
        if (
            scientific.heavy is not None and heavy_frame is None
            or any(frame is None for frame in trace_frames)
            or any(frame is None for frame in available)
        ):
            return False
        rebound_available = (
            frozenset((navigation.current,))
            if scientific.plot_mode == "Single"
            and navigation.current is not None
            else frozenset(available)
        )
        owned_by_id = {id(frame): frame for frame in navigation.frames}
        if (
            navigation.current is None
            or not any(
                frame is navigation.current for frame in rebound_available
            )
            or any(
                owned_by_id.get(id(frame)) is not frame
                for frame in rebound_available
            )
        ):
            return False
        self._last_scientific_projection = replace(
            scientific,
            heavy=(
                None
                if scientific.heavy is None
                else replace(scientific.heavy, frame=heavy_frame)
            ),
            traces=tuple(
                replace(trace, frame=frame)
                for trace, frame in zip(
                    scientific.traces, trace_frames, strict=True,
                )
            ),
            heavy_available=rebound_available,
        )
        return True

    def _settle_terminal_browse(
        self,
        outcome: object,
    ) -> bool:
        handoff = self._processed_browser.terminal_handoff
        request = None if handoff is None else handoff.request
        if (
            type(outcome) is not BrowseLoadOutcome
            or request is None
            or outcome.request is not request
        ):
            return False
        captured = (
            self._context_controller.capture_loaded_browse(request)
            if outcome.status is BrowseLoadStatus.READY
            else None
        )
        settlement = self._processed_browser.settle_terminal(
            outcome, captured
        )
        if settlement is None:
            self._release_native_plot_axis_transition_for_retry(handoff.run_identity)
            return False
        handoff = settlement.handoff
        navigation = self._context_controller.navigation
        by_label = {
            frame.local_frame_label: frame for frame in navigation.frames
        }
        current = by_label.get(handoff.current_label)
        selected = tuple(
            by_label[label]
            for label in handoff.selected_labels
            if label in by_label
        )
        if self._processed_browser.auto_last and navigation.frames and selected:
            self._context_controller.select_navigation(
                navigation.frames[-1], selected
            )
        elif self._processed_browser.auto_last and navigation.frames:
            # None of the Run's chosen frames is in this output (a finite Append that ended on a scan it showed from
            # its saved record): Auto Last's own rule, not an empty selection (beamline 2026-10-23: "Refused: Browse
            # 1-D navigation is incomplete", every plot empty).
            self._context_controller.select_latest_navigation(
                plot_mode=self._preferences.plot_mode
            )
        elif current is not None:
            self._context_controller.select_navigation(current, selected)
        self._consume_native_plot_axis_transition(handoff.run_identity)
        if not settlement.reuse_seal_authorized:
            # An ordinary terminal Browse may preserve its exact frame-label
            # choice, but only a writer-authenticated seal can authorize
            # zero-copy reuse of the acquisition scientific arrays.
            return False
        view = self._shell.scientific
        try:
            source_navigation = FrameNavigationProjection(
                view.navigation_frame_keys,
                view.navigation_current_key,
                view.navigation_selected_keys,
            )
        except (TypeError, ValueError):
            return False
        authorization = (
            self._processed_browser.build_terminal_rebind_authorization(
                handoff,
                source_navigation,
                self._context_controller.navigation,
            )
        )
        matches = self._terminal_scientific_matches(
            handoff, self._context_controller.navigation,
        )
        if matches and authorization is not None:
            self._processed_browser.authorize_terminal_rebind(
                settlement.presentation,
                authorization,
            )
        return bool(matches and authorization is not None)

    def _begin_processed_terminal_paint(
        self,
        presentation: TerminalBrowsePresentation,
        *,
        reuse_science: bool,
    ) -> TerminalBrowsePaintRequest | None:
        try:
            captured = self._context_controller.capture_loaded_browse(
                presentation.request
            )
        except BaseException:
            captured = None
        return self._processed_browser.begin_terminal_paint(
            presentation,
            captured,
            owns_request=self._context_controller.owns_browse_request(
                presentation.request
            ),
            reuse_science=reuse_science,
        )

    def _complete_processed_terminal_paint(
        self,
        request: TerminalBrowsePaintRequest,
        *,
        applied: bool,
    ) -> None:
        completion = self._processed_browser.complete_terminal_paint(
            TerminalBrowsePaintReceipt(
                request,
                applied,
                self._scientific_repaint_pending,
            )
        )
        if completion.schedule_repaint:
            self._scientific_repaint_pending = True
            self._ensure_timer()
            return
        if completion.retired:
            self._refresh_event_shell(
                preserve_scientific=True,
                skip_scientific_projection=True,
                suppress_detector_demand=True,
            )

    def _refresh_event_shell(
        self,
        *,
        preserve_scientific: bool = False,
        skip_scientific_projection: bool = False,
        rebind_scientific_navigation: bool = False,
        suppress_detector_demand: bool = False,
        allow_batch_terminal_paint: bool = False,
        terminal_paint: TerminalBrowsePaintRequest | None = None,
    ) -> None:
        started = (
            time.monotonic()
            if self._quartile_refresh_identity is not None
            else None
        )
        if preserve_scientific:
            self._refresh_shell(
                preserve_scientific=True,
                skip_scientific_projection=skip_scientific_projection,
                rebind_scientific_navigation=rebind_scientific_navigation,
                suppress_detector_demand=suppress_detector_demand,
                allow_batch_terminal_paint=allow_batch_terminal_paint,
                terminal_paint=terminal_paint,
            )
        else:
            self._refresh_shell(
                suppress_detector_demand=suppress_detector_demand,
                allow_batch_terminal_paint=allow_batch_terminal_paint,
                terminal_paint=terminal_paint,
            )
        if started is None:
            return
        identity = self._lifecycle.active_run_identity
        if identity is not self._quartile_refresh_identity:
            return
        completed, total = self._progress.completed, self._progress.total
        if total < 4 or completed <= 0 or completed > total:
            return
        thresholds = (
            (total + 3) // 4,
            (total + 1) // 2,
            (3 * total + 3) // 4,
        )
        index = next(
            (
                candidate
                for candidate, threshold in enumerate(thresholds)
                if completed <= threshold
            ),
            3,
        )
        self._quartile_refresh_seconds[index] += max(
            0.0, time.monotonic() - started,
        )

    def _terminal_timing_with_gui_refresh(
        self,
        timing: StandardTerminalTiming | None,
        identity: RunIdentity,
    ) -> StandardTerminalTiming | None:
        if (
            timing is None
            or timing.quartiles is None
            or identity is not self._quartile_refresh_identity
        ):
            return timing
        quartiles = timing.quartiles
        details = tuple(
            item for item in quartiles.details if item[0] != "gui_refresh"
        ) + ((
            "gui_refresh",
            tuple(float(value) for value in self._quartile_refresh_seconds),
        ),)
        return replace(
            timing,
            quartiles=StandardQuartileTiming(
                quartiles.frame_counts,
                details,
                quartiles.compute_counts,
            ),
        )

    def _record_artifact_progress(self, event: StandardRunEvent) -> None:
        artifact = event.artifact
        if not artifact or event.artifact_total <= 0:
            return
        prior = self._artifact_progress.get(artifact)
        completed = event.artifact_completed
        published = 0
        if prior is not None:
            completed = max(completed, prior.completed)
            published = prior.published
        if event.kind not in {
            StandardEventKind.FINISHED,
            StandardEventKind.STOPPED,
            StandardEventKind.FAILED,
        }:
            # FRAME_READY and the non-terminal directory folds report the
            # exact displayed prefix.  A terminal event may instead advance
            # durable completion after projection failed; do not mislabel
            # that unwitnessed suffix as navigable.
            published = max(published, event.artifact_completed)
        self._artifact_progress[artifact] = ArtifactProgress(
            artifact,
            min(completed, event.artifact_total),
            event.artifact_total,
            min(published, completed, event.artifact_total),
        )

    def _polling_needed(self) -> bool:
        operations = getattr(self, "_workspace_operations", None)
        analysis_slot = getattr(self, "_analysis_slot", None)
        try:
            if (
                (operations is not None and operations.owned)
                or (analysis_slot is not None and analysis_slot.owned)
            ):
                return True
        except Exception:
            return True
        authored = getattr(self, "_authored_assets", None)
        if getattr(authored, "phase", None) in {
            AuthoredAssetPhase.TERMINAL_READY,
            AuthoredAssetPhase.CONFIRM_ISSUED,
        }:
            return True
        if (
            self._metadata_operations.polling_needed
            or (self._scan_roi_dialog is not None and self._scan_roi_dialog._roi_preview_waiting)
            or self._admission is not None
            or getattr(self._context_controller, "viewer_1d_loading", False)
            or getattr(self._context_controller, "viewer_1d_cleanup_pending", False)
            or self._context_controller.viewer_2d_loading
            or self._context_controller.viewer_poll_pending
            or self._pending_viewer_2d_path is not None
            or self._context_controller.browse_pending
            or self._context_controller.browse_preview_polling_needed
            or self._deferred_browse_reopen is not None
            or self._browse_1d_release_debt is not None
            or self._processed_browser.polling_needed
            or self._scientific_repaint_pending
        ):
            return True
        if self._batch_terminal.needs_polling or self._failed_cleanup_pending() or self._terminal_hold is not None:
            return True
        if self._lifecycle.phase not in {
            RunPhase.IDLE,
            RunPhase.FAILED,
            RunPhase.CLOSED,
        }:
            return True
        context = self._context_controller.acquisition_context
        display = (
            None if context is None else context.publication_store
        )
        worker = getattr(display, "hydration_thread", None)
        return worker is not None and worker.is_alive()

    def _ensure_timer(self) -> None:
        if not self._run_timer.isActive():
            self._run_timer.start()

    def _release_browse_1d_debt(self) -> bool:
        bundle = self._browse_1d_release_debt
        if bundle is None:
            return True
        try:
            bundle.release()
        except BaseException:
            if not self._closing and not self._closed:
                self._ensure_timer()
            return False
        if not bundle.released:
            if not self._closing and not self._closed:
                self._ensure_timer()
            return False
        self._browse_1d_release_debt = None
        return True

    def _settle_browse_1d_before_drain(self) -> bool:
        """Gate all poll-driven context mutation on page-held cache custody."""

        if not self._release_browse_1d_debt():
            return False
        self._retry_pending_average_reload()
        return self._browse_1d_release_debt is None

    def _release_raw_display_background(self) -> None:
        """A detector-mode change (Thumbnail or Full Raw, also the raw pop-up opening and closing) changes only the
        raw image: it lets a raw background go, and keeps Int's 1-D and 2-D ones, whose values it does not touch
        (LIVE-1218-VIEWER2D-BG; his words: "If it is dropped on selection change what is the point of it at all?")."""
        owner = getattr(self, "_background_owner", None)
        background = None if owner is None else owner.projection()
        if background is not None and background[0] == "raw":
            self._release_display_background()

    def _set_detector_mode(self, mode: str) -> bool:
        if mode == "thumbnail":
            terminal = self._batch_terminal.presentation
            terminal_was_waiting = bool(
                terminal is not None and terminal.awaiting_full_raw
            )
            if self._preferences.detector_mode != mode:
                self._retire_batch_presentation()
            if self._preferences.detector_mode != mode: ScatteringWorkspace._release_raw_display_background(self)
            if not terminal_was_waiting:
                self._context_controller.clear_full_raw()
            self._detector_demand_frame = None
            self._preferences = replace(
                self._preferences, detector_mode=mode,
                detector_pending=False, detector_diagnostic="",
            )
            return True
        if mode != "full":
            return False
        available, reason = self._context_controller.full_raw_availability()
        if not available:
            self._notice(reason)
            self._preferences = replace(
                self._preferences, detector_mode="thumbnail",
                detector_available=False, detector_pending=False,
                detector_diagnostic=reason,
            )
            return False
        if self._preferences.detector_mode != mode:
            self._retire_batch_presentation()
        if self._preferences.detector_mode != mode: ScatteringWorkspace._release_raw_display_background(self)
        self._detector_demand_frame = None
        self._preferences = replace(
            self._preferences, detector_mode=mode,
            detector_available=True, detector_pending=False,
            detector_diagnostic="",
        )
        return True

    def _sync_detector_demand(self) -> None:
        controller = self._context_controller
        selection = getattr(controller, "selection", None)
        owner = (
            selection.owner
            if selection is not None
            and selection.kind is ContextKind.ACQUISITION
            else None
        )
        if owner != self._detector_scope_owner:
            if self._detector_scope_owner is not None or self._preferences.detector_mode == "full":
                controller.clear_full_raw()
            self._detector_scope_owner = owner
            self._detector_demand_frame = None
            self._preferences = replace(
                self._preferences, detector_mode="thumbnail",
                detector_pending=False, detector_diagnostic="",
            )
        available, reason = controller.full_raw_availability()
        current = controller.navigation.current
        if (self._preferences.detector_mode == "full" and available
                and current is not None and current is not self._detector_demand_frame):
            token = controller.request_full_current()
            self._detector_demand_frame = current
            if token is not None:
                self._ensure_timer()
        resident, pending, diagnostic = controller.full_raw_status()
        if self._preferences.detector_mode == "full" and not resident and not pending:
            diagnostic = diagnostic or "Full Raw detector pixels unavailable."
        current = self._preferences
        state = (available, pending, diagnostic or reason)
        if state != (current.detector_available, current.detector_pending, current.detector_diagnostic):
            self._preferences = replace(current, detector_available=state[0], detector_pending=state[1], detector_diagnostic=state[2])

    def _browse_snapshot_is_exact_current(
        self,
        scientific: object,
        requested_contract: object,
    ) -> bool:
        """Authorize transient retention only for the adopted Browse scope."""

        snapshot = getattr(scientific, "browse_trace_snapshot", None)
        captured = self._capture_current_loaded_browse()
        navigation = self._context_controller.navigation
        if (
            snapshot is None
            or type(requested_contract) is not tuple
            or not requested_contract
            or captured is None
            or getattr(scientific, "browse_science_contract", None)
            != requested_contract
            or snapshot.science_contract != requested_contract
            or snapshot.plot_mode != self._preferences.plot_mode
            or getattr(scientific, "plot_mode", None) != snapshot.plot_mode
        ):
            return False
        request = captured.request
        selection = captured.selection
        artifact = captured.target
        if (
            selection is not self._context_controller.selection
            or request.source_path != artifact
            or navigation.current is None
        ):
            return False
        expected_logical = navigation.selected
        logical = snapshot.logical_frames
        display = snapshot.display_frames
        traces = getattr(scientific, "traces", ())
        heavy = getattr(scientific, "heavy", None)
        heavy_available = getattr(scientific, "heavy_available", ())
        return bool(
            len(logical) == len(expected_logical)
            and all(
                retained is current
                and retained.artifact == artifact
                and self._context_controller.owns_frame(retained)
                for retained, current in zip(
                    logical, expected_logical, strict=True,
                )
            )
            and len(traces) == len(display)
            and all(
                trace.frame is frame
                and frame.artifact == artifact
                and self._context_controller.owns_frame(frame)
                for trace, frame in zip(traces, display, strict=True)
            )
            and all(
                frame.artifact == artifact
                and self._context_controller.owns_frame(frame)
                for frame in heavy_available
            )
            and (
                heavy is None
                or heavy.frame is navigation.current
                and heavy.frame.artifact == artifact
                and self._context_controller.owns_frame(heavy.frame)
            )
        )

    def _refresh_shell(
        self,
        *,
        preserve_display: bool = False,
        preserve_scientific: bool = False,
        skip_scientific_projection: bool = False,
        rebind_scientific_navigation: bool = False,
        suppress_detector_demand: bool = False,
        allow_batch_terminal_paint: bool = False,
        terminal_paint: TerminalBrowsePaintRequest | None = None,
    ) -> None:
        explicit_preserve_display = preserve_display
        explicit_preserve_scientific = preserve_scientific
        # A Run reads an already-processed output's scalar rows only while the display divides by a Norm Channel.
        executor = getattr(self, "_run_executor", None)
        if hasattr(executor, "display_normalization"):  # a StandardRunExecutor; other executors have no such read
            executor.display_normalization = (
                self._preferences.norm_channel.strip() not in {"", "None", "Norm Channel"})
        allow_batch_terminal_paint = bool(
            allow_batch_terminal_paint
            and self._batch_ready_to_paint() is not None
        )
        batch_science_hold = (
            self._batch_terminal.active and not allow_batch_terminal_paint
            or self._retain_outgoing_display and self._progress.terminal
        )
        # The worker can rescope the one mutable acquisition context after its
        # event queue snapshot but before this GUI refresh.  Catch up only an
        # already-selected exact acquisition owner; Browse remains untouched.
        if self._context_controller.synchronize_acquisition_scope():
            if not batch_science_hold:
                preserve_scientific = False
                skip_scientific_projection = False
                rebind_scientific_navigation = False
        if explicit_preserve_display or explicit_preserve_scientific:
            preserve_scientific = True
            skip_scientific_projection = True
        if batch_science_hold:
            preserve_display = True
            preserve_scientific = True
            skip_scientific_projection = True
            rebind_scientific_navigation = False
            suppress_detector_demand = True
        controller = self._context_controller
        browse = controller.browse_context
        selection = controller.selection
        selected_invalidated_browse = (
            type(browse) is BrowseContext
            and browse.invalidated
            and not browse.released
            and type(selection) is DisplaySelection
            and selection.kind is ContextKind.BROWSE
            and selection.names(browse)
        )
        pending_browse_replacement = (
            controller.browse_pending
            and browse is None
            and type(selection) is DisplaySelection
            and selection.kind is ContextKind.BROWSE
        )
        if (
            selected_invalidated_browse
            or self._processed_browser.preserve_science
            or pending_browse_replacement
        ):
            preserve_scientific = True
            skip_scientific_projection = True
            rebind_scientific_navigation = False
            suppress_detector_demand = True
        if (
            (skip_scientific_projection or rebind_scientific_navigation)
            and not preserve_scientific
        ):
            raise ValueError(
                "scientific projection shortcuts require paint preservation"
            )
        snapshot = self._intents.snapshot()
        intent = snapshot.thaw()
        controls = self._project_controls(snapshot)
        permitted, blocker = self._start_permitted()
        tool = tool_from_mode_text(intent.processing_mode)
        viewer_2d = (tool is Tool.IMAGE_VIEWER or selection is not None
                     and selection.kind is ContextKind.VIEWER_2D)
        viewer_1d = (tool is Tool.XYE_VIEWER or selection is not None
                     and selection.kind is ContextKind.VIEWER_1D)
        viewer = viewer_1d or viewer_2d
        if tool in {Tool.XYE_VIEWER, Tool.IMAGE_VIEWER, Tool.STITCH, Tool.RSM}:
            cleanup = (self._context_controller.viewer_1d_cleanup_pending
                       if viewer_1d else self._context_controller.viewer_2d_cleanup_pending)
            mutating_busy = self._mutating_operation_busy()
            blocked = (self._closing or self._closed
                       or cleanup
                       or mutating_busy
                       or self._context_controller.browse_pending
                       or self._lifecycle.active_run_identity is not None
                       or self._lifecycle.attempt_run_identity is not None
                       or viewer_2d and intent.live_mode
                       and self._context_controller.run_identity is None)
            permitted = not blocked and (
                self._lifecycle.phase is RunPhase.IDLE
                or self._lifecycle.phase is RunPhase.FAILED
                and self._lifecycle.reset_permitted)
            blocker = ("2D Viewer Live requires a retained acquisition session"
                       if viewer_2d and intent.live_mode
                       and self._context_controller.run_identity is None
                       else f"{'1D' if viewer_1d else '2D'} Viewer cleanup remains pending" if cleanup
                       else "Browse cleanup remains pending" if self._context_controller.browse_pending
                       else "Workspace is closing" if self._closing or self._closed
                       else "Analysis operation is still active" if mutating_busy and self._analysis_operation_busy()
                       else "Experiment operation is still active" if mutating_busy
                       else "Viewer unavailable during active run" if blocked else "")
        navigation = self._context_controller.navigation
        if not suppress_detector_demand:
            self._sync_detector_demand()
        if self._preferences.slice_pins:
            retained_pins = tuple(
                pin
                for pin in self._preferences.slice_pins
                if self._context_controller.owns_frame(pin.frame)
            )
            if retained_pins != self._preferences.slice_pins:
                self._preferences = replace(
                    self._preferences,
                    slice_pins=retained_pins,
                )
        live_update = self._lifecycle.phase in {
            RunPhase.STARTING,
            RunPhase.RUNNING,
            RunPhase.PAUSING,
            RunPhase.PAUSED,
            RunPhase.RESUMING,
            RunPhase.STOPPING,
        }
        # One capture owns every projection branch, including the sparse cache
        # route and preserve-only shell refreshes.
        self._context_controller.capture_norm_aggregate_for_refresh()
        cache_trace_snapshot = None
        cache_plan = None
        cache_preferences = None
        cache_current_preview = None
        cache_adoption_missing = False
        cache_terminal_diagnostic = ""
        cache_retry_needed = False
        selection = self._context_controller.selection
        browse_selected = bool(
            selection is not None and selection.kind is ContextKind.BROWSE
        )
        requested_plot_axis = self._preferences.plot_axis
        if self._preferences.share_axis:
            requested_plot_axis = (
                share_plot_axis_for_image(self._preferences.image_axis)
                or requested_plot_axis
            )
        # Sparse 1-D rows can serve only their native axis (or Q/2theta
        # conversion). Every other offered axis comes from the selected cake,
        # including GI chi and Q derived from a qip/qoop-only result.
        cake_axis_requested = requested_plot_axis == "chi"
        if browse_selected and browse is not None and navigation.current is not None:
            catalog = browse.scalar_catalog
            row = None if catalog is None else catalog.row(navigation.current.local_frame_label)
            if row is not None:
                # Match the shared projection: Share Axis follows only a cake
                # actually offered in Int 2D, never an absent/hidden map.
                allow_cake = intent.processing_mode == "Int 2D" and row.active_mode_2d is not None
                share_cake_axis = self._preferences.share_axis and allow_cake
                requested_plot_axis = self._preferences.plot_axis
                if share_cake_axis:
                    requested_plot_axis = (
                        share_plot_axis_for_image(self._preferences.image_axis) or requested_plot_axis
                    )
                native_axis = next((
                    native_1d_plot_axis(unit)
                    for mode, _label, unit, _log in catalog.axes_1d
                    if mode == row.active_mode_1d
                ), None)
                if row.active_mode_2d in {"qip_qoop", "q_chi", "exit_angles"}:
                    image_axis, requested_plot_axis = resolve_gi_display_axes(
                        row.active_mode_2d, row.modes_2d, native_axis,
                        self._preferences.image_axis, requested_plot_axis,
                        allow_cake=allow_cake,
                        chi_axis=("chi" if dict(row.two_d_kinds).get("q_chi")
                                  is TwoDKind.Q_CHI else "chi_gi"),
                    )
                    if share_cake_axis:
                        requested_plot_axis = (
                            share_plot_axis_for_image(image_axis) or requested_plot_axis
                        )
                    self._preferences = replace(
                        self._preferences, image_axis=image_axis,
                        plot_axis=requested_plot_axis,
                    )
                else:
                    # A selection a GI result left (Qᵢₚ, a GI map) is not offered here: without this its 1-D
                    # trace was asked for Qᵢₚ and never drawn (BROWSE-1D-128). An offered one stays untouched.
                    image_axis, plot_axis = resolve_standard_display_axes(
                        native_axis, self._preferences.image_axis, self._preferences.plot_axis,
                        allow_cake=allow_cake,
                    )
                    if (image_axis, plot_axis) != (self._preferences.image_axis, self._preferences.plot_axis):
                        self._preferences = replace(
                            self._preferences, image_axis=image_axis, plot_axis=plot_axis,
                        )
                        requested_plot_axis = (
                            share_plot_axis_for_image(image_axis) or plot_axis
                            if share_cake_axis else plot_axis
                        )
                cake_axis_requested = requested_plot_axis != native_axis and not (
                    {requested_plot_axis, native_axis} <= {"Q", "2theta"}
                )
        browse_cache_supported = bool(
            browse_selected
            and intent.processing_mode in {"Int 1D", "Int 2D"}
            and self._preferences.plot_mode in {
                "Single", "Overlay", "Waterfall", "Average", "Sum",
            }
            and not self._preferences.slice_enabled
            and not self._preferences.slice_pins
            # the 1-D cache holds the native pattern only: an Average or Sum of cake cuts (a χ axis) stays refused
            and not (self._preferences.plot_mode in {"Average", "Sum"} and cake_axis_requested)
        )
        held = getattr(self, "_browse_1d_detached", None)
        if held is not None and (not browse_cache_supported or controller.browse_pending
                or held[0].selection is not selection):
            self._browse_1d_detached = None
        browse_slices = bool(
            browse_selected
            and intent.processing_mode == "Int 2D"
            and self._preferences.plot_mode in {"Single", "Overlay", "Waterfall"}
            and (self._preferences.slice_enabled or self._preferences.slice_pins
                 or cake_axis_requested)
        )
        if not browse_slices:
            self._context_controller.cancel_browse_slices()
        if skip_scientific_projection:
            payloads = ()
        elif browse_slices:
            # Heavy images remain on the exact-current preview lane. Selected
            # cuts read only saved cakes independently, off the GUI thread.
            preview = (
                self._context_controller.request_current_browse_preview()
                if self._release_browse_1d_debt() else None
            )
            payloads = () if preview is None else (preview,)
        elif browse_selected and not browse_cache_supported:
            payloads = ()
            cache_adoption_missing = True
            cache_terminal_diagnostic = (
                "Browse cache display is unavailable for Average/Sum or this operation."
            )
            preserve_scientific = True
            self._scientific_repaint_pending = False
            self._notice(cache_terminal_diagnostic)
        elif browse_cache_supported:
            payloads = ()
            adopted = None
            cache_runtime_status = None
            runtime = None
            cache_preferences = self._preferences
            if self._release_browse_1d_debt():
                # Detector/cake hydration stays on the exact-current preview
                # lane; sparse 1-D reads are admitted only by the target plan.
                cache_current_preview = (
                    self._context_controller.request_current_browse_preview()
                )
                runtime = self._context_controller.project_browse_1d_cache(
                    preferences=self._preferences,
                    was_waterfall_active=(
                        self._shell.scientific.bottom_waterfall_active
                    ),
                )
                if runtime is not None:
                    cache_runtime_status = runtime.status
                    try:
                        adopted = prepare_browse_1d_display(runtime)
                    except Browse1DReleaseDebt as error:
                        self._browse_1d_release_debt = error.bundle
                        cache_retry_needed = True
                    except Browse1DDisplayRefusal as error:
                        cache_terminal_diagnostic = str(error)
                        self._notice(cache_terminal_diagnostic)
            else:
                cache_retry_needed = True
            if adopted is not None and (
                self._preferences is not cache_preferences
                or not self._context_controller.browse_1d_plan_is_current(
                    adopted.plan
                )
            ):
                adopted = None
                cache_retry_needed = True
            if adopted is None:
                # Every refusal is fail-closed, but only an incomplete sparse
                # read, an exact release debt, or detected drift can make
                # progress by polling.  Terminal REFUSED must not spin.
                cache_retry_needed = _browse_1d_cache_retry_needed(
                    cache_runtime_status,
                    transient=(
                        cache_retry_needed
                        or self._browse_1d_release_debt is not None
                    ),
                )
                cache_adoption_missing = True
                if not cache_retry_needed:
                    cache_terminal_diagnostic = (
                        cache_terminal_diagnostic
                        or (
                            runtime.diagnostic
                            if runtime is not None
                            else "Browse 1-D runtime is unavailable."
                        )
                        or "Browse 1-D display was refused."
                    )
                    self._notice(cache_terminal_diagnostic)
                    self._browse_1d_refusal_notice = cache_terminal_diagnostic
                    if self._preferences.plot_mode in {"Average", "Sum"}:
                        # an Average or Sum refused draws nothing: the view must not fold the curves it holds (a
                        # display sample, or an earlier selection) beside the notice
                        self._shell.scientific.clear_trace_history()
                # Compatibility is checked against the fully projected
                # presentation contract below.  Until then, do not expose a
                # payload-free projection that could retain a stale hybrid.
                preserve_scientific = True
                self._scientific_repaint_pending = cache_retry_needed
                if cache_retry_needed:
                    self._ensure_timer()
            else:
                payloads = adopted.payloads
                refusal = getattr(self, "_browse_1d_refusal_notice", "")
                if refusal and self._notice_text == refusal:
                    self._notice("")  # an earlier Browse refusal no longer holds
                self._browse_1d_refusal_notice = ""
                cache_trace_snapshot = adopted.trace_snapshot
                cache_plan = adopted.plan
                current = navigation.current
                if (
                    type(cache_current_preview) is StandardDisplayPayload
                    and current is not None
                    and cache_current_preview.frame_key is current
                    and not any(
                        payload.frame_key is current for payload in payloads
                    )
                ):
                    # A plot-options-filtered current remains a heavy-only
                    # participant; it is never renumbered into the sparse rows.
                    payloads = (*payloads, cache_current_preview)
                self._scientific_repaint_pending = False
        else:
            payloads = self._context_controller.project_navigation(
                preferences=self._preferences,
                processing_mode=intent.processing_mode,
                live_update=live_update,
            )
        resident_frames = self._context_controller.resident_frame_keys
        current = navigation.current
        replacement_identity = (
            self._lifecycle.active_run_identity
            or self._lifecycle.attempt_run_identity
        )
        replacement_ready = (
            replacement_identity is not None
            and self._context_controller.run_identity is replacement_identity
            and current is not None
            and current.run_identity is replacement_identity
            and any(
                payload.frame_key is current for payload in payloads
            )
            and any(frame is current for frame in resident_frames)
        )
        if (
            not self._batch_terminal.active
            and
            not preserve_scientific
            and self._retain_outgoing_display
            and replacement_ready
        ):
            self._retain_outgoing_display = False
        preserve_display = (
            preserve_display
            or self._retain_outgoing_display
            and not batch_science_hold
            and not explicit_preserve_scientific
        )
        observation = self._source_selection.observation
        source = intent.source_spec
        if observation is None or observation.source != source:
            source_count = None
            source_count_is_files = False
            source_count_includes_immediate = False
        else:
            source_count = observation.observed_file_count
            source_count_is_files = (
                type(source) is DirectorySourceSpec
                or is_single_image_spec(source)
            )
            source_count_includes_immediate = (
                observation.file_count_scope
                is SourceCountScope.SELECTED_PLUS_IMMEDIATE
            )
        projection_progress = self._batch_terminal.project_progress(
            self._progress
        )
        browser = self._processed_browser.projection()
        viewer_current, viewer_paths = (
            self._context_controller.viewer_1d_artifact_selection
            if viewer_1d else ("", ()))
        # The 2D file intent: a deferred open, else the open context's file
        # (still loading its catalog, or clearing).
        context_2d = self._context_controller.viewer_2d_context
        viewer_2d_current = (self._pending_viewer_2d_path
                             or getattr(context_2d, "original_path", "") or ""
                             ) if tool is Tool.IMAGE_VIEWER else ""
        projection = self._context_projection.build_shell(
            browse_open=self._context_controller.browse_lifecycle_admissible(),
            revision=self._shell_revision,
            controls=controls,
            controls_readiness=self._controls_readiness,
            phase=self._lifecycle.phase,
            intent=intent,
            contexts=self._context_controller.projectable_contexts,
            selection=self._context_controller.selection,
            navigation=navigation,
            payloads=payloads,
            resident_frames=resident_frames,
            progress=projection_progress,
            preferences=self._preferences,
            browser_directory=browser.directory,
            browser_catalog_index=browser.scan_index,
            browser_transient_frame=browser.transient_frame,
            viewer_1d_current_path=viewer_current,
            viewer_2d_current_path=(os.path.abspath(viewer_2d_current)
                                    if viewer_2d_current else ""),
            viewer_1d_selected_paths=viewer_paths,
            viewer_waterfall_active=self._shell.scientific.bottom_waterfall_active,
            date_sorted=browser.date_sorted,
            auto_last=browser.auto_last,
            all_frames=browser.all_frames,
            executor_available=self._run_executor is not None,
            start_permitted=permitted,
            start_blocker=blocker,
            notice=((self._context_controller.viewer_1d_diagnostic if viewer_1d
                     else self._context_controller.viewer_2d_diagnostic)
                    if viewer else self._notice_text),
            source_count=source_count,
            source_count_is_files=source_count_is_files,
            source_count_includes_immediate=(
                source_count_includes_immediate
            ),
            norm_aggregate=self._context_controller.norm_aggregate,
            presentation_background=self._background_owner.projection(),
            presentation_background_frame_values=getattr(self._background_owner, "frame_values", None),
            presentation_background_follows_in_view=True,  # the view subtracts a 1-D one from every curve
        )
        if (controller.selection is not None
                and controller.selection.kind is ContextKind.BROWSE
                and navigation.current is not None):
            projection = replace(projection, scientific=replace(
                projection.scientific, browse_artifact=navigation.current.artifact))
        if browse_slices and not skip_scientific_projection:
            science = projection.scientific
            cuts = self._context_controller.project_browse_slices(
                preferences=replace(self._preferences, plot_axis=requested_plot_axis),
                norm_channel=("" if science.norm_channel == "Norm Channel" else science.norm_channel),
            )
            pending = cuts is not None and cuts.pending
            diagnostic = ("Browse slicing is unavailable." if cuts is None
                          else cuts.diagnostic or ("Loading selected slices…" if pending else ""))
            self._scientific_repaint_pending = pending
            if pending:
                self._ensure_timer()
            if diagnostic != self._notice_text:
                self._notice(diagnostic)
            projection = replace(projection, scientific=replace(
                science,
                plot_axis=requested_plot_axis,
                traces=() if cuts is None else cuts.traces,
                pinned_traces=() if cuts is None else cuts.pinned_traces,
                replace_trace_history=True,
                status=diagnostic,
            ))
        projection = replace(
            projection,
            scientific=replace(
                projection.scientific,
                background_enabled=not self._mutating_operation_busy(),
            ),
            external_tools=self._external_tools.project(
                nexus=self._qualify_external_nexus(
                    validate_disk=False,
                ),
            ),
        )
        pending_average = self._workspace_operations.average_pending
        if (
            pending_average is not None
            and self._workspace_operations.current_identity
            is self._workspace_operations.average_identity
        ):
            pending_readiness = (
                "Average cleanup pending · Run retries · Stop cancels"
            )
            projection = replace(
                projection,
                run=replace(
                    projection.run,
                    readiness=pending_readiness,
                    readiness_tooltip=pending_average.diagnostic,
                    ready=True,
                    run_enabled=True,
                    stop_enabled=True,
                ),
            )
        if cache_adoption_missing:
            prior = self._last_scientific_projection
            retention_compatible = self._browse_snapshot_is_exact_current(
                prior,
                projection.scientific.browse_science_contract,
            )
            if cache_terminal_diagnostic or not retention_compatible:
                self._browse_1d_detached = None
                if (cache_retry_needed and not cache_terminal_diagnostic
                        and prior is not None and (prior.traces or prior.heavy is not None)):
                    # Keep only the existing capped, labeled screen raster;
                    # foreign scientific arrays are still released below.
                    self._shell.scientific._begin_viewer_loading_snapshot(
                        projection.scientific.processing_mode)
                # INCOMPLETE may retain only an exact-current Browse snapshot.
                # A terminal refusal/no-runtime state cannot, and a changed
                # request, navigation, artifact, mode, axis, or options cannot
                # label foreign science as the requested pending presentation.
                diagnostic = (
                    cache_terminal_diagnostic
                    or "Loading Browse 1-D display for changed settings…"
                )
                preserve_scientific = False
                preserve_display = False
                projection = replace(
                    projection,
                    scientific=replace(
                        projection.scientific,
                        heavy_available=frozenset(),
                        traces=(),
                        heavy=None,
                        title="Current",
                        status=diagnostic,
                        retain_display=False,
                        browse_trace_snapshot=None,
                        browse_artifact=(projection.scientific.browse_artifact
                                         if cache_retry_needed and not cache_terminal_diagnostic else ""),
                    ),
                )
        if cache_trace_snapshot is not None:
            trace_by_id = {
                id(trace.frame): trace
                for trace in projection.scientific.traces
            }
            display_traces = tuple(
                trace_by_id[id(frame)]
                for frame in cache_trace_snapshot.display_frames
                if (
                    id(frame) in trace_by_id
                    and trace_by_id[id(frame)].frame is frame
                )
            )
            if len(display_traces) != len(
                cache_trace_snapshot.display_frames
            ):
                self._scientific_repaint_pending = True
                self._ensure_timer()
                return
            cache_trace_snapshot = replace(
                cache_trace_snapshot,
                science_contract=(
                    replace(
                        projection.scientific,
                        traces=display_traces,
                    ).browse_science_contract
                ),
            )
            projection = replace(
                projection,
                scientific=replace(
                    projection.scientific,
                    traces=display_traces,
                    browse_trace_snapshot=cache_trace_snapshot,
                ),
            )
        authorization = (
            terminal_paint.authorization
            if (
                rebind_scientific_navigation
                and type(terminal_paint) is TerminalBrowsePaintRequest
                and terminal_paint.mode is TerminalPaintMode.REBIND
            )
            else None
        )
        if cache_trace_snapshot is not None and (
            cache_plan is None
            or self._preferences is not cache_preferences
            or not self._context_controller.browse_1d_plan_is_current(
                cache_plan
            )
            or projection.scientific.browse_science_contract
            != cache_trace_snapshot.science_contract
        ):
            self._scientific_repaint_pending = True
            self._ensure_timer()
            return
        try:
            self._shell.browser.set_filename_mode(intent.processing_mode)
            if not preserve_display:
                self._shell.browser.reconcile_detector_mode(projection.scientific)
                choice, _ = heavy_residency_choice(intent.run_options)
                self._shell.browser.reconcile_heavy_residency(
                    choice,
                    next_run=any(value is not None for value in (
                        self._lifecycle.active_run_identity,
                        self._lifecycle.attempt_run_identity,
                    )),
                )
            apply_options = {"preserve_display": preserve_display}
            if preserve_scientific:
                apply_options["preserve_scientific"] = True
            if cache_trace_snapshot is not None:
                apply_options["replace_scientific_on_failure"] = True
            self._shell.scientific.expect_display_background(
                self._background_owner.active_key)
            follow = getattr(self._shell.scientific, "follow_display_background", None)
            if callable(follow):  # a 1-D background: the view subtracts it from every curve it draws
                follow(getattr(self._background_owner, "follow_trace", None))
            self._shell.apply_state(projection, **apply_options)
            # A resident preview can precede the sparse rows, or a pending browser
            # gesture can preserve outgoing paint. Only stamp the projection the
            # shared shell actually reconciled, never the independently read payload.
            if (not preserve_display and not preserve_scientific
                    and not self._shell.browser.frame_selection_pending):
                heavy = projection.scientific.heavy
                if (cache_plan is not None and intent.processing_mode == "Int 1D"
                        and not controller.browse_pending and controller.browse_1d_plan_is_current(cache_plan)):
                    # Keep the detached native patterns and their monitor metadata after paint. Images and
                    # angular support stay in their existing owners.
                    self._browse_1d_detached = (cache_plan, tuple(
                        replace(payload, view=FrameView(
                            payload.view.label, axis_1d=payload.view.axis_1d,
                            intensity_1d=payload.view.intensity_1d,
                            metadata_numeric=payload.view.metadata_numeric), extra_views_2d={})
                        for payload in adopted.payloads
                    ))
                ScatteringWorkspace._stamp_click_perf(
                    self,
                    cache_trace_snapshot is not None and bool(projection.scientific.traces),
                    heavy is not None and heavy.frame is navigation.current and (
                        heavy.cake is not None
                        or heavy.raw is not None and projection.scientific.processing_mode != "Int 1D"
                    ),
                )
            comparison_notice = self._shell.scientific.browse_comparison_notice
            if comparison_notice and comparison_notice != self._notice_text:
                self._notice(comparison_notice)
            viewer_loading = (
                controller.viewer_1d_loading
                if viewer_1d
                else controller.viewer_2d_loading
                if viewer_2d
                else False
            )
            # Match the shell's paint gate: a completed read can precede the
            # trailing browser gesture, which still postpones scientific paint.
            if (not preserve_display and not preserve_scientific
                    and not self._shell.browser.frame_selection_pending
                    and not viewer_loading
                    and not (cache_adoption_missing and cache_retry_needed)):
                self._shell.scientific.drop_viewer_loading_snapshot()
            if rebind_scientific_navigation:
                prior_scientific = self._last_scientific_projection
                prior_trace_history = (
                    self._shell.scientific.trace_history_projections
                )
                rebound = (
                    type(authorization) is TerminalRebindAuthorization
                    and prior_scientific is not None
                    and prior_scientific.browse_trace_snapshot is None
                    and self._context_controller.terminal_rebind_is_current(
                        authorization,
                    )
                    and self._rebind_last_scientific_projection(
                        authorization,
                    )
                    and self._shell.scientific.rebind_navigation(
                        authorization,
                        heavy_available=(
                            self._last_scientific_projection.heavy_available
                        ),
                    )
                    and self._shell.scientific.reconcile_rebound_trace_axis(
                        prior_trace_history,
                        self._last_scientific_projection,
                        navigation,
                    )
                    and self._context_controller
                    .commit_rebound_navigation_projection(
                        self._shell.scientific.trace_history_keys,
                        preferences=self._preferences,
                        processing_mode=intent.processing_mode,
                    )
                )
                self._scientific_repaint_pending = not rebound
        except Exception as error:
            _LOG.exception("Passive shell render failed")
            self._shell.scientific.drop_viewer_loading_snapshot()
            if cache_trace_snapshot is not None:
                self._browse_1d_detached = None
                self._last_scientific_projection = None
                self._scientific_repaint_pending = True
                self._ensure_timer()
            if viewer:
                self._last_scientific_projection = None
                if viewer_1d: self._clear_viewer_1d_renderer(close=True)
            self._notice(
                "Passive shell render failed: "
                f"{detached_exception_strings(error)[2]}"
            )
            return
        if not preserve_scientific:
            self._scientific_repaint_pending = bool(
                cache_adoption_missing and cache_retry_needed
            )
            scientific, heavy = (
                projection.scientific,
                projection.scientific.heavy,
            )
            self._last_scientific_projection = (None
                if scientific.processing_mode == "Int 1D" and heavy is not None
                and heavy.detector_source == "full" else scientific)
            self._context_controller.commit_navigation_projection(
                tuple(frame for frame in self._shell.scientific.trace_history_keys
                      if self._context_controller.owns_frame(frame)),
                excluded=tuple(frame for frame in self._shell.scientific.excluded_trace_keys
                               if self._context_controller.owns_frame(frame)),
            )
            self._sync_fit_batches()  # a fit window's Batch follows what Int shows
            rendered_axis = self._shell.scientific.rendered_image_axis
            if rendered_axis is not None:
                self._rendered_image_axis = rendered_axis
            if not preserve_display:
                self._last_live_plot_at = time.monotonic()
        if (
            not preserve_display
            and not preserve_scientific
            and not self._shell.browser.frame_selection_pending
        ):
            self._waterfall_candidate_count = (
                self._shell.scientific.trace_row_count
            )
        self._shell_revision += 1

    def _project_folder_edit_permitted(self) -> bool:
        phase = self._lifecycle.phase
        return (
            not self._closing and not self._closed
            and self._admission_state is None
            and not self._experiment_operation_busy()
            and (phase is RunPhase.IDLE
                 or phase is RunPhase.FAILED and self._lifecycle.reset_permitted)
            and not self._context_controller.viewer_1d_cleanup_pending
            and not self._context_controller.viewer_2d_cleanup_pending
        )

    def _refresh_poni_fact(self, snapshot: RunIntentSnapshot | None = None) -> bool:
        """Refresh only at explicit edits, idle activation and actual Run entry."""
        prior = (self._detector_summary_text, self._poni_ready, self._poni_detector_name)
        intent = (snapshot or self._intents.snapshot()).thaw()
        self._detector_summary_text = detector_summary(intent.poni_file, intent.mask_file)
        self._poni_ready = detector_calibration_ready(intent.poni_file)
        self._poni_detector_name = poni_detector(intent.poni_file)
        changed = prior != (self._detector_summary_text, self._poni_ready, self._poni_detector_name)
        if changed:
            self._experiment_readiness_key = None
        return changed

    def _project_controls(
        self, snapshot: RunIntentSnapshot
    ):
        intent = snapshot.thaw()
        observation = self._source_selection.project_observation(snapshot)
        operation_identity = self._workspace_operations.current_identity
        operation_active = (operation_identity is not None and not self._closing and not self._closed)
        operation_busy = self._experiment_operation_busy()
        authored_active = (
            operation_active
            and operation_identity is self._authored_assets.operation_identity
            and self._authored_assets.phase is AuthoredAssetPhase.RUNNING
        )
        calibration_active = authored_active and self._authored_assets.asset == "poni"
        mask_active = authored_active and self._authored_assets.asset == "mask"
        reintegrate_active = (
            operation_active
            and operation_identity
            is self._workspace_operations.reintegrate_identity
        )
        phase = self._lifecycle.phase
        if self._authoring_dependency_availability is None or (
            phase is RunPhase.IDLE
            or phase is RunPhase.FAILED and self._lifecycle.reset_permitted
        ):
            # Disabled authoring actions do not need filesystem discovery on
            # every plot refresh. Recheck when eligible; launch also validates.
            self._authoring_dependency_availability = (
                resolve_calibration_executable() is not None,
                resolve_mask_executable() is not None,
            )
        calibrate_dependency_available, mask_dependency_available = (
            self._authoring_dependency_availability
        )
        calibrate_available = (
            not self._closing and not self._closed
            and self._admission_state is None
            and (phase is RunPhase.IDLE or phase is RunPhase.FAILED
                 and self._lifecycle.reset_permitted)
            and calibrate_dependency_available
        )
        mask_available = (not self._closing and not self._closed and self._admission_state is None
            and (phase is RunPhase.IDLE or phase is RunPhase.FAILED and self._lifecycle.reset_permitted)
            and mask_dependency_available)
        controls = project_controls(
            snapshot,
            observation,
            self._lifecycle.phase,
            advanced_editor_available=(
                self._advanced_settings_editor is not None
            ),
            source_mode_override=self._source_selection.mode,
            detector_summary_override=self._detector_summary_text,
            detector_name_override=self._poni_detector_name,
            calibrate_available=calibrate_available,
            calibrate_dependency_available=calibrate_dependency_available,
            operation_busy=operation_busy,
            calibration_active=calibration_active,
            mask_available=mask_available,
            mask_dependency_available=mask_dependency_available,
            mask_active=mask_active,
            reintegrate_available=(not self._closing and not self._closed
                and self._admission_state is None
                and not self._context_controller.browse_pending
                and intent.processing_mode != "Int 1D (XYE)"
                and (phase is RunPhase.IDLE or phase is RunPhase.FAILED
                     and self._lifecycle.reset_permitted)
                and self._capture_current_loaded_browse() is not None),
            reintegrate_active=reintegrate_active,
            reintegrate_dimension=(
                self._workspace_operations.reintegrate_dimension
            ),
            reintegrate_stop_accepted=(
                self._workspace_operations.reintegrate_cancel_accepted
            ),
        )
        if not self._project_folder_edit_permitted():
            controls = replace(controls, fields=tuple(
                replace(field, enabled=False,
                        reason="Project Folder is locked during Run or cleanup.")
                if field.path == PROJECT_ROOT else field
                for field in controls.fields
            ))
        if self._analysis_operation_busy():
            conflicting = {
                "calibrate",
                "make_mask",
                "reintegrate_1d",
                "reintegrate_2d",
            }
            section_actions = {
                section: tuple(
                    replace(
                        action,
                        enabled=False,
                        reason="Analysis operation is still active.",
                    )
                    if action.action.value in conflicting
                    else action
                    for action in actions
                )
                for section, actions
                in controls.section_actions.items()
            }
            controls = replace(
                controls,
                section_actions=section_actions,
            )
        project_key = (
            str(intent.project_root or ""),
            project_output_request(intent.save_path, intent.project_root),
        )
        if project_key != self._project_readiness_key:
            self._project_readiness = project_header_projection(controls)
            self._project_readiness_key = project_key
        experiment_key = (
            bool(intent.gi.enabled),
            str(intent.poni_file or ""),
        )
        if experiment_key != self._experiment_readiness_key:
            self._experiment_readiness = experiment_header_projection(
                controls, calibration_ready=self._poni_ready,
            )
            self._experiment_readiness_key = experiment_key
        self._controls_readiness = ControlsReadinessProjection(
            self._project_readiness,
            self._experiment_readiness,
            processing_header_projection(controls),
        )
        return controls

    def _start_permitted(self) -> tuple[bool, str]:
        if self._closing or self._closed:
            return False, "Workspace is closing"
        if self._mutating_operation_busy():
            return False, (
                "Analysis operation is still active"
                if self._analysis_operation_busy()
                else "Experiment operation is still active"
            )
        if self._run_executor is None or self._pipeline is None:
            return False, "Execution is unavailable"
        admission = self._admission_state
        if admission is not None:
            if not admission.releasing:
                return False, (
                    "Finishing prior display cleanup…"
                    if admission.admission_receipt is not None
                    else "Checking output targets…"
                )
            released = admission.release_receipt
            if (
                released is not None
                and released.cleanup_status is CleanupStatus.CLEANED
            ):
                return False, "Finishing prior display cleanup…"
            return False, "Output cleanup remains pending"
        if self._context_controller.browse_pending:
            handoff = self._processed_browser.terminal_handoff
            if (
                handoff is not None
                and self._context_controller.owns_browse_request(
                    handoff.request
                )
            ):
                return False, "Loading finalized Browse context…"
            return False, "Browse cleanup remains pending"
        presentation = self._processed_browser.terminal_presentation
        if (
            presentation is not None
            and self._processed_terminal_presentation_is_current(
                presentation
            )
        ):
            return False, "Loading finalized Browse context…"
        phase = self._lifecycle.phase
        intent = self._intents.snapshot().thaw()
        if (phase in {RunPhase.IDLE, RunPhase.FAILED}
                and tool_from_mode_text(intent.processing_mode) in {Tool.INT_1D, Tool.INT_2D}
                and not self._poni_ready):
            return False, ("Needs PONI" if not intent.poni_file else
                           "Needs PONI · Choose a readable, parseable PONI calibration.")
        if phase is RunPhase.IDLE:
            return True, ""
        if phase is RunPhase.FAILED and self._lifecycle.reset_permitted:
            return True, ""
        return False, (
            "Standard cleanup remains pending"
            if phase is RunPhase.FAILED
            else f"Run is {phase.value}"
        )

    def _edit_run_strip(
        self, kind: ShellCommandKind, value: object
    ) -> None:
        if kind is ShellCommandKind.SET_OUTPUT_POLICY:
            self._on_field_value(OUTPUT_MODE, value)
            return
        snapshot = self._intents.snapshot()
        candidate = snapshot.thaw()
        release_outgoing_display = False
        viewer_source = None
        browse_source = None
        if kind is ShellCommandKind.SET_PROCESSING_MODE:
            if type(value) is not str or not value:
                return
            if value in {"Stitch 1D", "Stitch 2D", "RSM"}:
                # This selection navigates to its retained page, in that mode (the native
                # RSM page too, AUD-9). Keep the integration intent intact for return
                # navigation; the host owns the active-operation and pending-cleanup fences.
                self._refresh_shell()
                self.modeRequested.emit("rsm" if value == "RSM" else "stitch", value)
                return
            controller = self._context_controller
            target_tool = tool_from_mode_text(value)
            if os.environ.get("XDART_VIEWER_DEBUG") == "1":
                print("viewer_mode", {"from": candidate.processing_mode, "to": value,
                    "browse": getattr(controller.browse_context, "requested_path", None),
                    "browse_pending": controller.browse_pending,
                    "one_d": getattr(controller.viewer_1d_context, "current_path", None),
                    "one_d_owned": controller.viewer_1d_owned,
                    "two_d": getattr(controller.viewer_2d_context, "original_path", None),
                    "current_artifact": getattr(controller.navigation.current, "artifact", None),
                    "selection": str(controller.selection)}, flush=True)
            if target_tool is Tool.IMAGE_VIEWER:
                selection = controller.selection
                browse = controller.browse_context
                if (
                    browse is not None
                    and selection is not None
                    and selection.names(browse)
                ):
                    # The caller's spelling: requested_path is case-folded on Windows (BrowseLoadRequest).
                    viewer_source = (getattr(browse.operation, "display_path", "")
                                     or browse.requested_path)
                else:
                    one_d = controller.viewer_1d_context
                    if (
                        controller.viewer_1d_owned
                        and type(one_d) is Viewer1DContext
                        and one_d is controller._runtime._viewer_1d
                        and selection is not None
                        and selection.kind is ContextKind.VIEWER_1D
                        and selection.names(one_d)
                        and one_d.current_path in one_d.paths
                        and Path(one_d.current_path).suffix.casefold()
                        == ".nexus"
                    ):
                        viewer_source = one_d.current_path
            elif target_tool in {Tool.INT_1D, Tool.INT_2D}:
                # Capture the selected processed path before the viewer clear
                # fence retires its context. Reopen through Browse: entry into
                # a viewer released that owner, even if its row is still shown.
                selection = controller.selection
                one_d = controller.viewer_1d_context
                two_d = controller.viewer_2d_context
                if (controller.viewer_1d_owned and one_d is not None
                        and selection is not None and selection.names(one_d)
                        and one_d.current_path in one_d.paths):
                    browse_source = one_d.current_path
                elif (controller.viewer_2d_owned and two_d is not None
                        and selection is not None and selection.names(two_d)):
                    browse_source = two_d.original_path
                if (browse_source is not None
                        and Path(browse_source).suffix.casefold() != ".nexus"):
                    browse_source = None
            if (controller.viewer_2d_owned
                    and target_tool is not Tool.IMAGE_VIEWER
                    and not self._clear_viewer_2d_renderer(close=True)):
                self._notice("2D Viewer cleanup remains pending")
                return
            if (getattr(controller, "viewer_1d_owned", False)
                    and target_tool is not Tool.XYE_VIEWER
                    and not self._clear_viewer_1d_renderer(close=True)):
                self._notice("1D Viewer cleanup remains pending")
                return
            # Closing XYE restores acquisition navigation. Resolve its source
            # after that clear, just as the browser resolves the restored row.
            if target_tool is Tool.IMAGE_VIEWER and viewer_source is None:
                selection = controller.selection
                acquisition = controller.acquisition_context
                if selection is None and acquisition is not None:
                    selection = controller.select_acquisition()
                frame = controller.navigation.current
                if (acquisition is not None and frame is not None
                        and selection is not None
                        and selection.kind is ContextKind.ACQUISITION
                        and selection.names(acquisition)
                        and controller.owns_frame(frame)
                        and Path(frame.artifact).suffix.casefold() == ".nexus"):
                    viewer_source = frame.artifact
            if value != candidate.processing_mode:
                self._retire_batch_presentation()
                release_outgoing_display = True
                self._retain_outgoing_display = False
                self._release_display_background()
                self._browse_1d_detached = None
            candidate.processing_mode = value
            if target_tool is not Tool.IMAGE_VIEWER:
                self._pending_viewer_2d_path = None
            if value == "Int 1D (XYE)":
                _drop_nexus_only_performance_options(candidate)
        elif kind is ShellCommandKind.SET_BATCH:
            if type(value) is not bool:
                return
            candidate.batch_mode = value
        elif kind is ShellCommandKind.SET_LIVE:
            if type(value) is not bool:
                return
            candidate.live_mode = value
        elif kind is ShellCommandKind.SET_CORES:
            if type(value) is not int or value < 1:
                return
            candidate.max_cores = value
        else:
            return
        result = self._intents.commit(
            candidate, expected_revision=snapshot.revision
        )
        self._reconcile_snapshot(snapshot, result.snapshot)
        if kind is ShellCommandKind.SET_LIVE:
            # Maintainer, 2026-10-26: "a little message when live mode is toggled saying that the run should be
            # paused/stopped to browse already processed scans".
            if result.snapshot.thaw().live_mode:
                self._notice(_LIVE_BROWSE_NOTE)
            elif self._notice_text == _LIVE_BROWSE_NOTE:
                self._notice("")
        if (viewer_source is not None
                and result.snapshot.thaw().processing_mode == candidate.processing_mode):
            self._open_viewer_2d_path(viewer_source)
        if (browse_source is not None
                and result.snapshot.thaw().processing_mode == candidate.processing_mode):
            self._select_scan(browse_source, reopen=True)
        if kind is ShellCommandKind.SET_PROCESSING_MODE and os.environ.get("XDART_VIEWER_DEBUG") == "1":
            print("viewer_mode_result", {"mode": result.snapshot.thaw().processing_mode,
                "viewer_source": viewer_source, "browse_source": browse_source,
                "two_d_state": getattr(controller.viewer_2d_context, "state", None),
                "two_d_loading": controller.viewer_2d_loading,
                "two_d_diagnostic": controller.viewer_2d_diagnostic,
                "notice": self._notice_text, "selection": str(controller.selection)}, flush=True)
        if release_outgoing_display:
            self._retain_outgoing_display = False
            self._refresh_shell()

    def _choose_viewer_1d_files(self) -> None:
        context = self._context_controller.viewer_1d_context
        if context is not None and context.state.value == "ready":
            if not self._clear_viewer_1d_renderer(
                paths=context.paths,
                current_path=context.current_path,
            ):
                self._notice("1D Viewer cleanup remains pending")
            self._ensure_timer(); return
        try:
            selected = self._viewer_1d_file_chooser(
                self._viewer_1d_start_directory()
            )
            if selected is None:
                return
            if type(selected) is not tuple:
                raise TypeError(
                    "1D Viewer chooser must return a tuple of paths"
                )
        except Exception as error:
            self._error_notice("1D Viewer refused", error); return
        self._open_viewer_1d_paths(selected)

    def _open_viewer_1d_paths(
        self,
        selected: tuple[str, ...],
        *,
        current_path: str | None = None,
    ) -> None:
        if (type(selected) is not tuple or not selected
                or any(type(path) is not str or not path for path in selected)
                or len(set(selected)) != len(selected)):
            return
        self._deferred_browse_reopen = None  # a Viewer replaces a scan kept for opening
        current_path = selected[0] if current_path is None else current_path
        if type(current_path) is not str or current_path not in selected:
            return
        self._retire_batch_presentation()
        self._retain_outgoing_display = False
        if (self._context_controller.viewer_2d_owned
                and not self._clear_viewer_2d_renderer(close=True)):
            self._notice("2D Viewer cleanup remains pending"); return
        context = self._context_controller.viewer_1d_context
        if context is not None and context.state.value == "ready":
            navigation = self._context_controller.navigation
            if (len(navigation.frames) == len(context.paths)
                    and all(path in context.paths for path in selected)):
                frame_by_path = dict(zip(context.paths, navigation.frames))
                if self._context_controller.select_viewer_1d(
                    frame_by_path[current_path],
                    tuple(frame_by_path[path] for path in selected),
                ):
                    # Already-owned files are a resident selection edit.
                    # Explicit Reload and new files retain the clear fence.
                    self._notice("")
                    self._refresh_shell()
                    return
            if not self._clear_viewer_1d_renderer(
                paths=selected,
                current_path=current_path,
            ):
                self._notice("1D Viewer cleanup remains pending")
            self._ensure_timer(); return
        try:
            request = self._context_controller.open_viewer_1d(
                selected,
                current_path=current_path,
            )
        except Exception as error:
            self._error_notice("1D Viewer refused", error); return
        if request is not None: self._notice("")
        self._ensure_timer()

    def _choose_viewer_1d_dialog(self, start: str):
        return tuple(file_dialogs.ask(self, "Open 1D Viewer sources", start=start, many=True,
                                      file_filter="1-D data (*)"))

    def _viewer_1d_start_directory(self) -> str:
        context = self._context_controller.viewer_1d_context
        return "" if context is None else os.path.dirname(context.paths[0])

    def _clear_viewer_1d_renderer(
        self,
        *,
        paths=None,
        current_path: str | None = None,
        close=False,
    ) -> bool:
        self._last_scientific_projection = None
        request = self._context_controller.begin_viewer_1d_renderer_clear(
            paths,
            current_path=current_path,
        )
        if request is not None and close: self._context_controller.close_viewer_1d()
        if request is None:
            if close:
                self._shell.scientific.drop_viewer_loading_snapshot()
            context = self._context_controller.viewer_1d_context
            cleared = context is None or context.state.value != "ready"
        elif getattr(request, "acknowledgement_identity", None) is not None:
            self._context_controller.poll_viewer_1d()
            cleared = not self._context_controller.viewer_1d_cleanup_pending
        else:
            try:
                receipt = (
                    self._shell.scientific.clear_viewer_1d(request, preserve_navigation=True)
                    if paths is not None and not close
                    else self._shell.scientific.clear_viewer_1d(request)
                )
            except Exception: return False
            try: cleared = self._context_controller.acknowledge_viewer_1d_renderer_clear(receipt)
            except Exception: return False
        return bool(cleared and (not close or self._context_controller.close_viewer_1d()))

    def _choose_viewer_2d_file(self, *, reload: bool) -> None:
        context = self._context_controller.viewer_2d_context
        if reload:
            selected = None if context is None else context.original_path
        else:
            try:
                selected = self._viewer_2d_file_chooser(
                    self._viewer_2d_start_directory())
            except Exception as error:
                self._error_notice("2D Viewer chooser failed", error)
                return
            if selected is None or type(selected) is not str or not selected:
                return
        self._open_viewer_2d_path(selected)

    def _open_viewer_2d_path(self, selected: str) -> None:
        if type(selected) is not str or not selected:
            return
        self._deferred_browse_reopen = None  # a Viewer replaces a scan kept for opening
        self._retire_batch_presentation()
        self._retain_outgoing_display = False
        if (getattr(self._context_controller, "viewer_1d_owned", False)
                and not self._clear_viewer_1d_renderer(close=True)):
            self._notice("1D Viewer cleanup remains pending"); return
        context = self._context_controller.viewer_2d_context
        if context is not None and not self._clear_viewer_2d_renderer(
            close=True, preserve_navigation=True,
        ):
            self._pending_viewer_2d_path = selected
            self._notice("2D Viewer cleanup remains pending")
            self._ensure_timer()
            return
        self._pending_viewer_2d_path = None
        try:
            request = self._context_controller.open_viewer_2d(selected)
        except Exception as error:
            self._error_notice("2D Viewer refused", error)
            return
        if request is not None:
            self._notice("")
        self._ensure_timer()

    def _choose_viewer_2d_dialog(self, start: str) -> str | None:
        selected = next(iter(file_dialogs.ask(self, "Open 2D Viewer source", start=start,
                                              file_filter=file_dialogs.ANY_FILTER)), "")
        return selected or None

    def _viewer_2d_start_directory(self) -> str:
        context = self._context_controller.viewer_2d_context
        return "" if context is None else os.path.dirname(context.original_path)

    def _clear_viewer_2d_renderer(self, *, close=False, preserve_navigation=False) -> bool:
        self._last_scientific_projection = None
        request = self._context_controller.begin_viewer_2d_renderer_clear()
        if request is None:
            if close and not preserve_navigation:
                self._shell.scientific.drop_viewer_loading_snapshot()
            cleared = self._context_controller.viewer_2d_frame is None
        else:
            try:
                receipt = (
                    self._shell.scientific.clear_viewer_2d(request, preserve_navigation=True)
                    if preserve_navigation
                    else self._shell.scientific.clear_viewer_2d(request)
                )
            except Exception:
                return False
            try:
                cleared = self._context_controller.acknowledge_viewer_2d_renderer_clear(
                    receipt)
            except Exception:
                return False
        return bool(cleared and (not close
                    or self._context_controller.close_viewer_2d()))

    def _edit_scientific_preference(
        self, command: ShellCommand
    ) -> bool:
        kind, value = command.kind, command.value
        controller = getattr(self, "_context_controller", None)
        selection = getattr(controller, "selection", None)
        viewer_1d = (selection is not None
                     and selection.kind is ContextKind.VIEWER_1D)
        if viewer_1d and (kind is ShellCommandKind.PIN_SLICE
                or kind is ShellCommandKind.SET_PLOT_MODE
                and type(value) is str and value in {"Average", "Sum"}):
            return False
        updates: dict[str, object] = {}
        # The preference fields a plot command changes are the shared reducer's (Int's rules, the Stitch
        # page's too); the workspace adds its own side effects.
        shared = scientific_preference_updates(
            self._preferences, command,
            shown_image_axis=getattr(self, "_rendered_image_axis", self._preferences.image_axis),
        )
        if kind is ShellCommandKind.SET_DETECTOR_MODE:
            return self._set_detector_mode(str(value))
        elif kind is ShellCommandKind.SET_PLOT_MODE:
            if shared is None:
                return False
            prior_mode = self._preferences.plot_mode
            if value != prior_mode:
                self._retire_batch_presentation()
            if not viewer_1d:
                ScatteringWorkspace._clear_presentation_targets(self)
            updates.update(shared)
            if value == "Single" and prior_mode != "Single" and not viewer_1d:
                self._shell.browser.cancel_pending_frame_selection()
                current = self._context_controller.navigation.current
                if current is not None:
                    self._context_controller.select_navigation(
                        current, (current,),
                    )
        elif kind is ShellCommandKind.PIN_SLICE:
            pin = shown_slice_pin(self._last_scientific_projection)
            navigation = self._context_controller.navigation
            if (
                pin is None
                or navigation.current is not pin.frame
                or not self._context_controller.owns_frame(pin.frame)
            ):
                return False
            existing = self._preferences.slice_pins
            existing_ids = {pin.projection_id for pin in existing}
            if pin.projection_id in existing_ids:
                return False
            updates["slice_pins"] = (*existing, pin)
        elif kind in {
            ShellCommandKind.SET_NORM_CHANNEL, ShellCommandKind.SET_COLOR_MAP,
            ShellCommandKind.SET_LOG_SCALE, ShellCommandKind.SET_IMAGE_AXIS,
            ShellCommandKind.SET_PLOT_AXIS, ShellCommandKind.SET_SHARE_AXIS,
            ShellCommandKind.SET_SLICE_ENABLED, ShellCommandKind.SET_SLICE_CENTER,
            ShellCommandKind.SET_SLICE_WIDTH, ShellCommandKind.SET_RANGE,
            ShellCommandKind.SET_PLOT_OPTION,
        }:
            if shared is None:
                return False
            updates.update(shared)
        elif kind is ShellCommandKind.SET_DATE_SORT:
            requested = bool(value)
            self._processed_browser.set_date_sorted(requested)
            return True
        elif kind is ShellCommandKind.SET_ALL_FRAMES:
            requested = bool(value)
            self._processed_browser.set_all_frames(requested)
            if requested and self._preferences.plot_mode in ALL_FRAMES_PLOT_MODES:
                ScatteringWorkspace._select_every_frame(self)  # as Show All did, the Run's frames too
            return True
        elif kind is ShellCommandKind.SET_AUTO_LAST:
            requested = bool(value)
            if self._processed_browser.set_auto_last(requested):
                self._retire_batch_presentation()
            ScatteringWorkspace._clear_presentation_targets(self)
            if self._processed_browser.auto_last:
                self._context_controller.select_latest_navigation(
                    plot_mode=self._preferences.plot_mode
                )
            return True
        elif kind is ShellCommandKind.CLEAR_1D:
            self._browse_1d_detached = None
            self._retire_batch_presentation()
            self._retain_outgoing_display = False
            background = self._background_owner.projection()
            if (background is not None and background[0] == "integrated_1d"
                    and not self._release_display_background()):
                return False
            if (background is None
                    and getattr(self, "_background_identity", None) is not None
                    and self._background_domain(self._intents.snapshot().thaw().processing_mode)
                    == "integrated_1d"):
                # Cancel a pending Set before it can promote against the same frame after Clear.
                self._release_display_background()
            if viewer_1d or getattr(controller, "viewer_1d_owned", False):
                return self._clear_viewer_1d_renderer(close=True)
            self._shell.browser.cancel_pending_frame_selection()
            self._shell.scientific.clear_trace_history()
            current = self._context_controller.navigation.current
            if self._context_controller.select_navigation(
                current, () if current is None else (current,)
            ):
                # All frames on: the fresh overlay holds every frame of the shown result
                ScatteringWorkspace._show_every_browse_frame(self)
            if self._preferences.slice_pins:
                self._preferences = replace(
                    self._preferences,
                    slice_pins=(),
                )
            return True
        else:
            return False
        background = self._background_owner.projection()
        domain = None if background is None else background[0]
        if domain is None and getattr(self, "_background_identity", None) is not None:
            domain = self._background_domain(self._intents.snapshot().thaw().processing_mode)
        if (domain == "integrated_1d" and kind is ShellCommandKind.PIN_SLICE) or any(
                key in updates and updates[key] != getattr(self._preferences, key)
                for key in _BACKGROUND_GRID_FIELDS.get(domain, ())):
            self._release_display_background()
        if (selection is not None and selection.kind is ContextKind.BROWSE
                and any(key in updates and updates[key] != getattr(self._preferences, key)
                        for key in ("norm_channel", "plot_axis", "slice_enabled",
                                    "slice_center", "slice_width"))):
            self._shell.scientific.clear_trace_history()
        self._preferences = replace(self._preferences, **updates)
        if kind is ShellCommandKind.SET_PLOT_MODE:
            # All frames: back in Single, Overlay or Waterfall, every frame again
            ScatteringWorkspace._show_every_browse_frame(self)
        return True

    def _render_start_outcome(self, outcome: object) -> None:
        self._release_native_plot_axis_transition_for_retry()
        if isinstance(outcome, (StartRefused, StartFailed)):
            self._notice(outcome.detail or outcome.reason.value)
        else:
            self._notice("Standard run was not started.")
        self._retry_deferred_gi_motor_default()
        self._refresh_shell(
            preserve_display=self._retain_outgoing_display,
        )

    def closeEvent(self, event: QtCore.QEvent) -> None:
        receipt = self.close_workspace()
        if receipt.cleanup_status is CleanupStatus.CLEANED:
            event.accept()
        else:
            event.ignore()

    def _schedule_deferred_delete_retry(self) -> None:
        if (
            self._deferred_delete_pending
            and not self._deferred_delete_reposted
            and not self._deferred_delete_retry_timer.isActive()
        ):
            self._deferred_delete_retry_timer.start()

    def _retry_deferred_delete(self) -> None:
        if (
            not self._deferred_delete_pending
            or self._deferred_delete_reposted
        ):
            return
        receipt = (
            self._terminal_close
            if self._closed
            else self.close_workspace()
        )
        if (
            receipt is None
            or receipt.cleanup_status is not CleanupStatus.CLEANED
        ):
            self._schedule_deferred_delete_retry()
            return
        self._deferred_delete_pending = False
        self._deferred_delete_reposted = True
        QtCore.QCoreApplication.postEvent(
            self, QtCore.QEvent(QtCore.QEvent.Type.DeferredDelete),
        )

    def event(self, event: QtCore.QEvent) -> bool:
        if (event.type() == QtCore.QEvent.WindowActivate
                and hasattr(self, "_poni_ready")
                and not self._closing and not self._closed
                and self._lifecycle.phase in {RunPhase.IDLE, RunPhase.FAILED}):
            # Replacing focused controls can activate the window again during
            # reconciliation. Unchanged PONI facts need no nested shell paint.
            if self._refresh_poni_fact():
                self._refresh_shell()
        if event.type() == QtCore.QEvent.DeferredDelete:
            if self._deferred_delete_pending:
                self._schedule_deferred_delete_retry()
                return True
            receipt = self.close_workspace()
            if receipt.cleanup_status is not CleanupStatus.CLEANED:
                self._deferred_delete_pending = True
                self._schedule_deferred_delete_retry()
                return True
        return super().event(event)

    def _connect(
        self, signal: Any, slot: Callable[..., object]
    ) -> None:
        signal.connect(slot)
        self._connections.append((signal, slot))

    def _on_field_draft(
        self, path: object, value: object
    ) -> None:
        if self._closing or self._closed:
            return
        if path == SOURCE_FILE:
            self._notice(
                "Choose an image file."
                if type(value) is not str or not value.strip()
                else ""
            )
            self._refresh_shell()
            return
        snapshot = self._intents.snapshot()
        reduced = reduce_control_edit(
            snapshot, path, value,  # type: ignore[arg-type]
            observation=self._source_selection.project_observation(snapshot),
        )
        self._notice(
            reduced.reason if isinstance(reduced, EditRefusal) else ""
        )
        self._refresh_shell()

    def _show_advanced_settings_dialog(
        self,
        snapshot: RunIntentSnapshot,
    ) -> AdvancedSettingsValues | None:
        dialog = self._advanced_dialog
        if dialog is None:
            dialog = AdvancedSettingsDialog(
                self, correction_inspector=self._inspect_detector_correction,
                gi_energy=self._gi_readout_energy,
            )
            self._advanced_dialog = dialog
            dialog.add_section(self.point_images)
        self._correction_inspections = {}
        original = self.point_images.document()
        try:
            result = dialog.edit(snapshot)
            if result is None:
                self.point_images.restore(original)
            return result
        finally:
            self._correction_inspections = {}

    @staticmethod
    def _gi_readout_energy(snapshot: RunIntentSnapshot) -> tuple[float | None, str]:
        """The energy the GI corrections group's read-only rows use: the selected PONI's (a Run binds each output's
        own acquisition energy; the readouts say which they use), or None without a readable PONI."""
        poni_file = str(snapshot.thaw().poni_file or "")
        if not poni_file:
            return None, "the PONI"
        try:
            from xrd_tools.integrate.calibration import load_poni
            wavelength = float(load_poni(poni_file).wavelength)
        except Exception:  # noqa: BLE001 - an unreadable PONI leaves the readouts without an energy, named there
            return None, "the PONI"
        return (1.239841984e-6 / wavelength if wavelength > 0 else None), "the PONI"

    def _inspect_detector_correction(
        self, role: str, path: str, min_fraction: float,
    ) -> object:
        """Check a dark or flat file against the current PONI's detector."""
        from .output_preflight import inspect_detector_correction

        poni_file = str(self._intents.snapshot().thaw().poni_file or "")
        return inspect_detector_correction(
            poni_file, path, role, min_fraction, cache=self._correction_inspections,
        )

    def _show_performance_diagnostics_dialog(
        self,
        snapshot: RunIntentSnapshot,
        plot_interval_ms: int,
    ) -> PerformanceDiagnosticsValues | None:
        dialog = self._performance_diagnostics_dialog
        if dialog is None:
            dialog = PerformanceDiagnosticsDialog(self)
            self._performance_diagnostics_dialog = dialog
        return dialog.edit(snapshot, plot_interval_ms)

    def _edit_performance_diagnostics(self) -> None:
        snapshot = self._intents.snapshot()
        try:
            values = self._performance_diagnostics_editor(
                snapshot, self._live_plot_interval_ms,
            )
        except Exception as error:
            self._error_notice("Performance diagnostics failed", error)
            return
        if values is None:
            return
        error = performance_diagnostics_error(values)
        if error:
            self._notice(error)
            self._refresh_shell()
            return
        candidate = snapshot.thaw()
        unsafe_unfunded_staging = False
        # XYE-only processing takes no pipeline choice, and the defaults need none stored: a Run that cannot take a
        # stored choice ignores it, so storing the defaults would only make it say so (1.2.10 review H3)
        _drop_nexus_only_performance_options(candidate)
        stores_choice = (candidate.processing_mode != "Int 1D (XYE)"
                         and not performance_diagnostics_are_defaults(values))
        if stores_choice:
            candidate.run_options["_post_g2_pipeline_v2"] = (
                values.pipeline_mapping()
            )
            candidate.run_options["_post_g2_output_diagnostics_v1"] = (
                values.output_diagnostics_mapping()
            )
            unsafe_unfunded_staging = (
                os.environ.get(_UNSAFE_UNFUNDED_STAGING_ENV, "").strip() == "1"
                and (
                    values.checkpoint,
                    values.staging_frame_cap,
                ) == (10_000, 10_008)
            )
            if unsafe_unfunded_staging:
                candidate.run_options[_UNSAFE_UNFUNDED_STAGING_KEY] = {
                    "mode": "UNSAFE_UNFUNDED",
                    "checkpoint": 10_000,
                    "staging_frame_cap": 10_008,
                    "max_frames": 3_621,
                }
        try:
            result = self._intents.commit(
                candidate, expected_revision=snapshot.revision,
            )
        except Exception as error:
            self._error_notice("Performance diagnostics commit failed", error)
            return
        if isinstance(result, IntentRecaptureRequired):
            self._notice(
                "Performance diagnostics edit was superseded; review current values."
            )
            self._refresh_shell()
            return
        self._live_plot_interval_ms = values.plot_interval_ms
        self._last_live_plot_at = None
        os.environ["XDART_PERF"] = "1"
        if values.quartile_telemetry:
            os.environ["XDART_PERF_QUARTILES"] = "1"
        else:
            os.environ.pop("XDART_PERF_QUARTILES", None)
        notice = "Performance diagnostics applied: timing is on and plot cadence is active now."
        if stores_choice:
            notice += (
                " Pipeline and output values take effect on the next Run that can take them (a non-Live, "
                "non-Batch Overwrite Run with NeXus output); other Runs ignore them and say so in the log."
            )
            if values.durable_fsync:
                notice += " Durable fsync is on: each checkpoint and the close wait for the disk."
        if values.quartile_telemetry:
            notice += (
                " Within-run quartile timing is enabled for the next run."
            )
        if stores_choice and values.staging_frame_cap > 64:
            notice += (
                f" Staging cap {values.staging_frame_cap} can increase memory "
                "with frame count and is subject to exact resource admission."
            )
        if unsafe_unfunded_staging:
            notice += (
                " UNSAFE UNFUNDED staging is active for this process: the "
                "64-frame grant is not enlarged, memory can grow with frame "
                "count, and crash recovery is delayed until terminal verify."
            )
        self._notice(notice)
        self._refresh_shell()

    def _edit_advanced_settings(self) -> None:
        if self._closing or self._closed:
            return
        if self._lifecycle.phase not in {
            RunPhase.IDLE,
            RunPhase.FAILED,
        }:
            self._notice("Controls are locked during the active run.")
            self._refresh_shell()
            return
        editor = self._advanced_settings_editor
        if editor is None:
            self._notice(
                "Advanced settings require a native vNext editor."
            )
            self._refresh_shell()
            return
        snapshot = self._intents.snapshot()
        try:
            values = editor(snapshot)
        except Exception as error:
            self._error_notice("Advanced settings failed", error)
            return
        if values is None:
            return
        reduced = reduce_advanced_settings(snapshot, values)
        if isinstance(reduced, EditRefusal):
            self._notice(reduced.reason)
            self._refresh_shell()
            return
        candidate = self.point_images.apply_intent(snapshot.thaw() if isinstance(reduced, EditNoChange) else reduced)
        if (isinstance(reduced, EditNoChange)
                and candidate.run_options == snapshot.thaw().run_options
                and candidate.source_spec == snapshot.thaw().source_spec):
            self._notice("")
            self._refresh_shell()
            return
        try:
            result = self._intents.commit(
                candidate,
                expected_revision=snapshot.revision,
            )
        except Exception as error:
            self._error_notice("Advanced settings commit failed", error)
            return
        if type(result) is IntentCommitAccepted:
            self._notice("")
            self._reconcile_snapshot(snapshot, result.snapshot)
        elif type(result) is IntentRecaptureRequired:
            self._notice(
                "Advanced edit superseded; review current values."
            )
            self._reconcile_snapshot(snapshot, result.snapshot)

    def _automatic_motor_permitted(self) -> bool:
        """Return whether an observation may revise the next-run intent."""

        return (
            self._admission is None
            and self._lifecycle.phase is RunPhase.IDLE
        )

    def _retry_deferred_gi_motor_default(self) -> SourceRefreshEffect:
        transition = self._source_selection.commit_deferred_motor_default(
            permitted=self._automatic_motor_permitted(),
        )
        return self._compose_source_transition(transition)

    def _record_native_plot_axis_edit(
        self,
        prior: RunIntentSnapshot,
        current: RunIntentSnapshot,
    ) -> None:
        """Remember an axis-following edit without touching outgoing paint."""

        prior_axis = _native_plot_axis_for_run(prior.thaw())
        target_axis = _native_plot_axis_for_run(current.thaw())
        if prior_axis is None or target_axis is None:
            self._native_plot_axis_transition = None
            return
        pending = self._native_plot_axis_transition
        if (
            pending is not None
            and pending.run_identity is None
            and pending.target_axis == prior_axis
        ):
            origin_axis = pending.origin_axis
            followed_origin = pending.followed_origin
        else:
            origin_axis = prior_axis
            followed_origin = self._preferences.plot_axis == prior_axis
        self._native_plot_axis_transition = (
            None
            if target_axis == origin_axis
            else _NativePlotAxisTransition(
                origin_axis,
                target_axis,
                followed_origin,
            )
        )

    def _bind_native_plot_axis_to_run(
        self,
        identity: RunIdentity,
        configuration: FrozenRunConfiguration,
    ) -> None:
        """Bind the pending axis-following receipt to one launched run."""

        pending = self._native_plot_axis_transition
        target_axis = _native_plot_axis_for_run(configuration)
        self._native_plot_axis_transition = (
            replace(pending, run_identity=identity)
            if (
                pending is not None
                and pending.run_identity is None
                and target_axis == pending.target_axis
            )
            else None
        )

    def _retire_native_plot_axis_transition(
        self,
        identity: RunIdentity | None = None,
    ) -> None:
        pending = self._native_plot_axis_transition
        if (
            pending is not None
            and (identity is None or pending.run_identity is identity)
        ):
            self._native_plot_axis_transition = None

    def _release_native_plot_axis_transition_for_retry(
        self,
        identity: RunIdentity | None = None,
    ) -> None:
        """Unbind an unpainted compatible transition for the next attempt."""

        pending = self._native_plot_axis_transition
        if (
            pending is None
            or identity is not None
            and pending.run_identity is not identity
        ):
            return
        current_axis = _native_plot_axis_for_run(
            self._intents.snapshot().thaw()
        )
        self._native_plot_axis_transition = (
            replace(pending, run_identity=None)
            if current_axis == pending.target_axis
            else None
        )

    def _consume_native_plot_axis_transition(
        self,
        identity: RunIdentity,
    ) -> bool:
        """Adopt one exact run's native axis at its first accepted paint."""

        pending = self._native_plot_axis_transition
        if pending is None or pending.run_identity is not identity:
            return False
        self._native_plot_axis_transition = None
        preferences = self._preferences
        if (
            not pending.followed_origin
            or preferences.share_axis
            or preferences.plot_axis != pending.origin_axis
        ):
            return False
        self._preferences = replace(
            preferences,
            plot_axis=pending.target_axis,
            slice_pins=_slice_pins_for_plot_axis(
                preferences.slice_pins,
                preferences.plot_axis,
                pending.target_axis,
            ),
        )
        return True

    def _on_field_value(
        self,
        path: object,
        value: object,
    ) -> None:
        if self._closing or self._closed:
            return
        if path == PROJECT_ROOT and not self._project_folder_edit_permitted():
            self._notice("Project Folder is locked during Run or cleanup.")
            self._refresh_shell()
            return
        if self._source_selection.owns_edit(path):
            self._apply_source_observation_transition(
                self._source_selection.edit(path, value)
            )
            return
        snapshot = self._intents.snapshot()
        reduced = reduce_control_edit(
            snapshot,
            path,  # type: ignore[arg-type]
            value,
            observation=self._source_selection.project_observation(snapshot),
        )
        if isinstance(reduced, EditRefusal):
            self._notice(reduced.reason)
            self._refresh_shell()
            return
        if isinstance(reduced, EditNoChange):
            self._notice("")
            self._refresh_shell()
            return
        result = self._intents.commit(
            reduced, expected_revision=snapshot.revision
        )
        if type(result) is IntentCommitAccepted:
            self._notice("")
            self._reconcile_snapshot(
                snapshot,
                result.snapshot,
            )
        elif type(result) is IntentRecaptureRequired:
            self._notice("Edit superseded; review current value.")
            self._reconcile_snapshot(snapshot, result.snapshot)

    def _request_observation(
        self, snapshot: RunIntentSnapshot
    ) -> None:
        transition = self._source_selection.request_observation(snapshot)
        self._apply_source_observation_transition(transition)

    def _queue_live_source_refresh(
        self, event: StandardRunEvent
    ) -> None:
        """Coalesce one Live discovery into one passive source observation."""
        self._source_selection.queue_live_refresh(
            event.run_identity,
            self._intents.snapshot(),
            active_identity=self._lifecycle.active_run_identity,
            phase=self._lifecycle.phase,
        )

    def _clear_live_source_refresh(self) -> None:
        self._source_selection.clear_live_refresh()

    @staticmethod
    def _deliver_observation(
        page_ref: weakref.ReferenceType["ScatteringWorkspace"],
        wake: SourceObservationWake,
    ) -> None:
        page = page_ref()
        if page is None:
            return
        try:
            if page._closing or page._closed:
                return
            page._observationFinished.emit(wake)
        except RuntimeError:
            return

    def _on_observation(
        self, wake: object
    ) -> None:
        if self._closing or self._closed:
            return
        transition = self._source_selection.consume(
            wake,
            active_identity=self._lifecycle.active_run_identity,
            phase=self._lifecycle.phase,
            automatic_motor_permitted=self._automatic_motor_permitted(),
            terminal_progress=self._progress.terminal,
        )
        self._apply_source_observation_transition(transition)

    def _compose_source_transition(
        self,
        transition: SourceSelectionTransition,
    ) -> SourceRefreshEffect:
        if type(transition) is not SourceSelectionTransition:
            return SourceRefreshEffect.NONE
        if transition.notice is not None:
            self._notice(transition.notice)
        source = self._intents.snapshot().thaw().source_spec
        status = transition.status
        if status is SourceStatusDirective.NO_SOURCE:
            self._source_status.show_no_source()
        elif status is SourceStatusDirective.CHECKING and source is not None:
            self._source_status.show_checking(_source_label(source))
        elif status is SourceStatusDirective.UNAVAILABLE and source is not None:
            self._source_status.show_unavailable(_source_label(source))

        if transition.reset_terminal_progress:
            self._progress = replace(
                self._progress,
                detail="",
                directory_files=None,
                terminal=False,
            )
        effect = transition.refresh
        receipt = transition.intent
        if receipt is not None:
            nested = self._apply_snapshot_effects(
                receipt.before,
                receipt.result.snapshot,
                preserve_terminal=transition.preserve_terminal,
            )
            nested_effect = self._compose_source_transition(nested)
            if nested_effect is SourceRefreshEffect.CONTROLS:
                effect = SourceRefreshEffect.CONTROLS

        observation = transition.observation
        if (
            status is SourceStatusDirective.OBSERVED
            and type(observation) is SourceObservation
            and self._source_selection.observation is observation
        ):
            self._source_status.render(observation)
        return effect

    def _apply_source_observation_transition(
        self,
        transition: SourceSelectionTransition,
    ) -> None:
        effect = self._compose_source_transition(transition)
        if effect is SourceRefreshEffect.CONTROLS:
            self._refresh_shell(
                preserve_display=True,
                preserve_scientific=True,
            )

    def _apply_snapshot_effects(
        self,
        prior: RunIntentSnapshot,
        current: RunIntentSnapshot,
        *,
        preserve_terminal: bool = False,
    ) -> SourceSelectionTransition:
        if (
            current.revision != prior.revision
            and self._progress.terminal
            and not preserve_terminal
        ):
            self._progress = replace(
                self._progress,
                detail="",
                directory_files=None,
                terminal=False,
            )
        token = self._admission
        if token is not None and current.revision != prior.revision:
            self._release_admission(token)
            self._refuse_preparing(token)
        prior_intent = prior.thaw()
        current_intent = current.thaw()
        if (self._lifecycle.phase in {RunPhase.IDLE, RunPhase.FAILED}
                and (prior_intent.poni_file != current_intent.poni_file
                     or prior_intent.source_spec != current_intent.source_spec
                     or prior_intent.processing_mode != current_intent.processing_mode)):
            self._refresh_poni_fact(current)
        if (
            _native_plot_axis_for_run(prior_intent)
            != _native_plot_axis_for_run(current_intent)
        ):
            self._record_native_plot_axis_edit(prior, current)
        pending_axis = self._native_plot_axis_transition
        if (
            pending_axis is not None
            and pending_axis.run_identity is None
            and _native_plot_axis_for_run(current_intent)
            != pending_axis.target_axis
        ):
            self._native_plot_axis_transition = None
        source_transition = self._source_selection.reconcile_source(
            prior,
            current,
        )
        if (prior_intent.save_path, prior_intent.project_root) != (current_intent.save_path, current_intent.project_root):
            self._deferred_browse_reopen = None
            self._deferred_browse_selection = None
        self._processed_browser.reconcile_intent(prior, current)
        ScatteringWorkspace._observe_operation_stamp(
            self,
            current.revision,
        )
        return source_transition

    def _reconcile_snapshot(
        self,
        prior: RunIntentSnapshot,
        current: RunIntentSnapshot,
        *,
        preserve_terminal: bool = False,
        retrying_grouping: bool = False,
    ) -> None:
        self.point_images.restore_intent(current.thaw(), retrying_grouping=retrying_grouping)
        source_transition = self._apply_snapshot_effects(
            prior,
            current,
            preserve_terminal=preserve_terminal,
        )
        self._compose_source_transition(source_transition)
        default_transition = (
            self._source_selection.commit_deferred_motor_default(
                permitted=self._automatic_motor_permitted(),
            )
        )
        self._compose_source_transition(default_transition)
        self._refresh_shell()

    def _choose_directory_dialog(
        self,
        _current: str,
        start_directory: str,
    ) -> str | None:
        chosen = next(iter(file_dialogs.ask(self, "Open processed data folder", start=start_directory,
                                            folder=True)), "")
        return chosen or None

    def _choose_authoring_source_dialog(
        self, asset: str, start_directory: str,
    ) -> str | None:
        if asset == "poni":
            title = "Choose calibration source image"
            file_filter = (
                "Calibration sources (*.tif *.tiff *.h5 *.hdf5 *.nxs "
                "*.nexus *.edf *.cbf *.img *.mar3450 *.raw);;All files (*)"
            )
        elif asset == "mask":
            title = "Choose TIFF or HDF5/NeXus source for mask"
            file_filter = (
                "Mask sources (*.tif *.tiff *.h5 *.hdf5 *.nxs *.nexus)"
            )
        else:
            return None
        selected = next(iter(file_dialogs.ask(self, title, start=start_directory, file_filter=file_filter)), "")
        return selected or None

    def _choose_control_path(self, path: object) -> None:
        if type(path) is not tuple or not all(
            type(part) is str for part in path
        ):
            self._notice("Unknown control.")
            return
        if path == PROJECT_ROOT and not self._project_folder_edit_permitted():
            self._notice("Project Folder is locked during Run or cleanup.")
            self._refresh_shell()
            return
        if path in {SOURCE_FILE, SOURCE_DIRECTORY}:
            snapshot = self._intents.snapshot()
            state = self._project_controls(snapshot)
            source_type = next(
                (
                    str(candidate.value)
                    for candidate in state.fields
                    if candidate.path == SOURCE_TYPE
                ),
                None,
            )
            self._choose_source_selection(source_type)
            return
        chooser = self._control_path_chooser
        if chooser is None:
            self.browseRequested.emit(path)
            return
        snapshot = self._intents.snapshot()
        state = self._project_controls(snapshot)
        field = next(
            (
                candidate
                for candidate in state.fields
                if candidate.path == path
            ),
            None,
        )
        if field is None:
            self._notice("Unknown control.")
            return
        current = "" if field.value is None else str(field.value)
        project_root = snapshot.thaw().project_root
        start_directory = browse_start_dir(
            current,
            fallback=project_root,
        )
        try:
            selected = chooser(path, current, start_directory)
        except Exception as error:
            self._error_notice("Browse failed", error)
            return
        if type(selected) is not str or not selected:
            return
        remember_browse_path(selected)
        self._on_field_value(path, selected)

    def _choose_source_selection(
        self,
        desired_mode: str | None = None,
    ) -> None:
        chooser = self._source_selection_chooser
        if chooser is None:
            self.sourceSelectionRequested.emit(desired_mode)
            self._refresh_shell()
            return
        intent = self._intents.snapshot().thaw()
        current = intent.source_spec
        requested_mode = desired_mode or self._source_selection.mode
        start_directory = browse_start_dir(
            _source_selection_path(current),
            fallback=intent.project_root,
        )
        try:
            selected = chooser(
                current,
                requested_mode,
                start_directory,
            )
        except Exception as error:
            self._error_notice("Choose source failed", error)
            return
        if selected is not None:
            remember_browse_path(_source_selection_path(selected))
            self.select_source(selected)
        else:
            self._refresh_shell()

    def _choose_browser_directory(self) -> None:
        project_root = self._intents.snapshot().thaw().project_root
        directory = self._processed_browser.directory
        start_directory = browse_start_dir(
            directory,
            fallback=project_root,
        )
        try:
            selected = self._browser_directory_chooser(
                directory,
                start_directory,
            )
        except Exception as error:
            self._error_notice("Open folder failed", error)
            return
        if type(selected) is not str or not selected:
            return
        remember_browse_path(selected)
        self._set_browser_directory(selected, explicit=True)

    def _set_browser_directory(
        self,
        selected: str,
        *,
        explicit: bool,
    ) -> None:
        if explicit:
            self._deferred_browse_reopen = None  # another folder replaces a scan kept for opening
        self._apply_processed_browser_transition(
            self._processed_browser.set_directory(
                selected,
                explicit=explicit,
            )
        )

    def _follow_processed_artifact(
        self,
        frame: DisplayFrameKey,
    ) -> None:
        self._apply_processed_browser_transition(
            self._processed_browser.follow_processed_artifact(frame)
        )

    def _request_browser_catalog(self) -> BrowserCatalogRequest | None:
        return self._processed_browser.request_catalog()

    def _poll_browser_catalog(self) -> None:
        """Observe idle external deletion/recreation without GUI-thread I/O."""
        self._apply_processed_browser_transition(
            self._processed_browser.poll_catalog()
        )

    @staticmethod
    def _deliver_browser_catalog(
        page_ref: weakref.ReferenceType["ScatteringWorkspace"],
        wake: BrowserCatalogWake,
    ) -> None:
        page = page_ref()
        if page is None:
            return
        try:
            if page._closing or page._closed:
                return
            page._browserCatalogFinished.emit(wake)
        except RuntimeError:
            return

    def _on_browser_catalog(self, wake: object) -> None:
        self._apply_processed_browser_transition(
            self._processed_browser.consume_catalog(wake)
        )

    def _apply_processed_browser_transition(
        self,
        transition: ProcessedBrowserTransition,
    ) -> None:
        if type(transition) is not ProcessedBrowserTransition:
            return
        if transition.notice is not None:
            self._notice(transition.notice)
        if transition.refresh is BrowserRefreshEffect.FULL:
            self._refresh_shell()
        elif transition.refresh is BrowserRefreshEffect.CATALOG:
            self._refresh_shell(
                preserve_scientific=True,
                skip_scientific_projection=True,
                suppress_detector_demand=True,
            )

    def _refuse_preparing(self, token: AdmissionToken) -> None:
        if (
            self._pipeline is not None
            and self._lifecycle.phase is RunPhase.PREPARING
        ):
            self._pipeline.refuse(
                token, StartRefusal.OUTPUT_PREFLIGHT
            )

    def _notice(self, message: str) -> None:
        self._notice_text = message
        self.noticeChanged.emit(message)

    def _error_notice(
        self, prefix: str, error: Exception
    ) -> None:
        _LOG.exception(prefix)
        self._notice(
            f"{prefix}: {detached_exception_strings(error)[2]}"
        )
        if not self._closed:
            self._refresh_shell()


#: Shown when Live is switched on: a running Run keeps the Browser's other scans closed.
_LIVE_BROWSE_NOTE = "Live is on: pause or stop the Run to browse the scans it has already processed."


def _source_label(source: SourceSelection | None) -> str:
    if source is None:
        return ""
    if type(source) is DirectorySourceSpec:
        return source.root.name
    return str(source.uri)


def _admission_release_is_exact(
    value: object, token: AdmissionToken
) -> bool:
    try:
        return (
            type(value) is AdmissionReleased
            and value.token is token
            and value.cleanup_status
            in {
                CleanupStatus.CLEANED,
                CleanupStatus.CLEANUP_PENDING,
            }
        )
    except Exception:
        return False


def _retirement_receipt_is_current(
    receipt: DisplayRetirementReceipt,
    current: RunIdentity | None,
) -> bool:
    return (
        receipt.released_for_admission
        and receipt.run_identity is current
    )


__all__ = ["ScatteringWorkspace"]
