"""Qt-free asynchronous owner for standalone Stitch preflight and execution."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from enum import Enum
import logging
from pathlib import Path
from threading import Lock
from typing import Any

from xdart.gui.pages.operation_owner import (
    OperationCancelled,
    OperationIdentity,
    OperationProgress,
    OperationRunLog,
    OperationTerminalStatus,
    SingleWorkerOwner,
)
from xdart.gui.pages.values import CloseReceipt, PageCleanup
from xrd_tools.analysis.stitch_operation import (
    StitchOperationCleanupPending,
    StitchOperationExecution,
    StitchOperationResult,
    StitchOperationVerificationError,
    read_stitch_contributor_view,
    stitch_contributor_raw_preview,
)
from xrd_tools.io.analysis_artifact import (
    AnalysisArtifactKind,
    AnalysisArtifactPayload,
    read_analysis_artifact,
)

from xrd_tools.core.frame_view import FrameView
from xrd_tools.io.frame_view import read_contributing_frame_view
from xrd_tools.analysis.stitch_metadata import StitchMetadataTable, read_stitch_metadata
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.io.export import write_stitch_xye
from xdart.utils import log_events

from .stitch_values import (
    StitchToolForm,
    StitchToolPreflight,
    prepare_stitch_tool,
)


_LOG = logging.getLogger(__name__)


def _run_log_start(label: str, target: str) -> None:
    log_events.banner(_LOG, "New Run · %s · %s", label, target, kind="run")


def _run_log_finish(label: str, target: str, status: str, warning: str | None) -> None:
    if warning:
        log_events.event(_LOG, logging.WARNING, "%s failed · %s: %s", label, target, warning)
    log_events.banner(_LOG, "End of Run · %s · %s", label, status, kind="run-end")


class StitchOwnerAction(str, Enum):
    REOPEN = "reopen"
    FRAME_READ = "frame-read"
    METADATA = "metadata"
    PREFLIGHT = "preflight"
    RUN = "run"
    RETRY_CLEANUP = "retry-cleanup"
    RETRY_VERIFICATION = "retry-verification"


class StitchOwnerOutcomeKind(str, Enum):
    REOPENED = "reopened"
    FRAME_READ = "frame-read"
    METADATA = "metadata"
    PREFLIGHT_READY = "preflight-ready"
    LIVE_APPEND = "live-append"
    LIVE_REFUSED = "live-refused"
    RESULT = "result"
    CLEANUP_PENDING = "cleanup-pending"
    VERIFICATION_PENDING = "verification-pending"


class StitchOwnerFinalization(str, Enum):
    NONE = "none"
    CLEANUP_PENDING = "cleanup-pending"
    VERIFICATION_PENDING = "verification-pending"


@dataclass(frozen=True, slots=True)
class StitchOwnerOutcome:
    """One returned worker value; pending outcomes retain execution in owner."""

    kind: StitchOwnerOutcomeKind
    preflight: StitchToolPreflight | None = None
    result: StitchOperationResult | None = None
    finalization_message: str = ""
    payload: AnalysisArtifactPayload | None = None
    artifact_path: str = ""
    frame_view: FrameView | None = None
    metadata: tuple[StitchMetadataTable, ...] | None = None

    live_blocked_target: object | None = None
    live_assets: tuple | None = None
    refusal_code: str = ""

    def __post_init__(self) -> None:
        if self.kind is StitchOwnerOutcomeKind.METADATA:
            if (type(self.metadata) is not tuple or not self.artifact_path
                or any(type(row) is not StitchMetadataTable for row in self.metadata)
                or any(value is not None for value in (self.frame_view, self.payload, self.preflight, self.result))):
                raise TypeError("Stitch metadata outcome is invalid")
            return
        if self.metadata is not None:
            raise TypeError("metadata belongs only to a metadata outcome")
        if self.kind is StitchOwnerOutcomeKind.FRAME_READ:
            if (type(self.frame_view) is not FrameView or not self.artifact_path
                or self.payload is not None or self.preflight is not None or self.result is not None):
                raise TypeError("Stitch frame read outcome is invalid")
            return
        if (
            self.frame_view is not None
            or
            type(self.kind) is not StitchOwnerOutcomeKind
            or type(self.finalization_message) is not str
            or type(self.artifact_path) is not str
            or (self.payload is not None and type(self.payload) is not AnalysisArtifactPayload)
            or (
                self.kind is StitchOwnerOutcomeKind.REOPENED
                and (self.payload is None or not self.artifact_path
                     or self.preflight is not None or self.result is not None)
            )
            or (
                self.kind is not StitchOwnerOutcomeKind.REOPENED
                and (self.payload is not None or self.artifact_path)
            )
            or (self.preflight is not None and type(self.preflight) is not StitchToolPreflight)
            or (self.result is not None and type(self.result) is not StitchOperationResult)
            or (
                self.kind is StitchOwnerOutcomeKind.PREFLIGHT_READY
                and (self.preflight is None or self.result is not None)
            )
            or (
                self.kind is StitchOwnerOutcomeKind.RESULT
                and (self.preflight is not None or self.result is None)
            )
            or (
                self.kind
                in {
                    StitchOwnerOutcomeKind.CLEANUP_PENDING,
                    StitchOwnerOutcomeKind.VERIFICATION_PENDING,
                }
                and (self.preflight is not None or self.result is not None)
            )
        ):
            raise TypeError("Stitch owner outcome is invalid")


@dataclass(frozen=True, slots=True)
class StitchOwnerUpdate:
    """Latest-only progress or one terminal suitable for a thin dialog."""

    identity: OperationIdentity
    action: StitchOwnerAction
    progress: OperationProgress | None = None
    terminal_status: OperationTerminalStatus | None = None
    outcome: StitchOwnerOutcome | None = None
    failure_module: str = ""
    failure_type: str = ""
    failure_message: str = ""
    stale: bool = False

    def __post_init__(self) -> None:
        terminal = self.terminal_status is not None
        if (
            type(self.identity) is not OperationIdentity
            or type(self.action) is not StitchOwnerAction
            or (self.progress is None) == (not terminal)
            or (
                self.progress is not None
                and (
                    type(self.progress) is not OperationProgress
                    or self.progress.identity is not self.identity
                )
            )
            or (
                terminal
                and type(self.terminal_status) is not OperationTerminalStatus
            )
            or (self.outcome is not None and type(self.outcome) is not StitchOwnerOutcome)
            or (
                self.outcome is not None
                and self.terminal_status is not OperationTerminalStatus.RETURNED
            )
            or (
                self.terminal_status is OperationTerminalStatus.RETURNED
                and self.outcome is None
            )
            or any(
                type(value) is not str
                for value in (
                    self.failure_module,
                    self.failure_type,
                    self.failure_message,
                )
            )
            or (
                self.terminal_status is OperationTerminalStatus.FAILED
                and not self.failure_type
            )
            or (
                self.terminal_status is not OperationTerminalStatus.FAILED
                and any(
                    (
                        self.failure_module,
                        self.failure_type,
                        self.failure_message,
                    )
                )
            )
            or type(self.stale) is not bool
        ):
            raise TypeError("Stitch owner update is invalid")

    @property
    def terminal(self) -> bool:
        return self.terminal_status is not None


@dataclass(frozen=True, slots=True)
class _FrameReadRequest:
    payload: AnalysisArtifactPayload
    frame_index: int
    scan: str | None = None
    source_root: str | None = None
    full_raw: bool = False
    scientific: bool = False

    def __post_init__(self):
        if (type(self.payload) is not AnalysisArtifactPayload
            or type(self.frame_index) is not int or self.frame_index < 0
            or (self.scan is not None and type(self.scan) is not str)
            or (self.source_root is not None and type(self.source_root) is not str)
            or type(self.full_raw) is not bool or type(self.scientific) is not bool):
            raise TypeError("Stitch frame read request is invalid")


@dataclass(frozen=True, slots=True)
class _WorkerCommand:
    action: StitchOwnerAction
    form_fingerprint: str
    form_revision: int
    form: StitchToolForm | None = None
    preflight: StitchToolPreflight | None = None
    execution: StitchOperationExecution | None = None
    artifact_path: str = ""
    frame_request: _FrameReadRequest | None = None
    metadata_payload: AnalysisArtifactPayload | None = None
    source_root: str | None = None
    #: a Run's frame workers (the run bar's Cores): the result is the same for any count
    workers: int = 1
    export_paths: tuple[str, ...] = ()
    export_project_root: str | None = None
    #: a Run's frozen “Record angular coverage” policy (an AngularSupportPolicy; None: the default)
    angular_support: Any = None

    live_handoff: object | None = None
    live_append: bool = False
    #: one planned output of a finite Run, prepared alone at its turn (SKIP-REFUSED-SCANS-1224)
    planned_output: object | None = None

    def __post_init__(self) -> None:
        if (
            type(self.action) is not StitchOwnerAction
            or type(self.workers) is not int
            or self.workers < 1
            or type(self.form_fingerprint) is not str
            or not self.form_fingerprint
            or type(self.form_revision) is not int
            or self.form_revision < 1
            or type(self.artifact_path) is not str
            or type(self.export_paths) is not tuple
            or any(type(path) is not str or not path or "\0" in path for path in self.export_paths)
            or (self.form is not None and type(self.form) is not StitchToolForm)
            or (
                self.preflight is not None
                and type(self.preflight) is not StitchToolPreflight
            )
            or (
                self.execution is not None
                and type(self.execution) is not StitchOperationExecution
            )
        ):
            raise TypeError("Stitch worker command is invalid")
        if self.action is StitchOwnerAction.METADATA:
            valid = (type(self.metadata_payload) is AnalysisArtifactPayload and bool(self.artifact_path)
                     and (self.source_root is None or type(self.source_root) is str)
                     and all(value is None for value in (self.form, self.preflight, self.execution)))
        elif self.action is StitchOwnerAction.FRAME_READ:
            valid = (type(self.frame_request) is _FrameReadRequest and bool(self.artifact_path)
                     and all(value is None for value in (self.form, self.preflight, self.execution)))
        elif self.action is StitchOwnerAction.REOPEN:
            valid = bool(self.artifact_path) and all(
                value is None for value in (self.form, self.preflight, self.execution)
            )
        elif self.action is StitchOwnerAction.PREFLIGHT:
            valid = self.form is not None and self.preflight is None and self.execution is None
        else:
            valid = (
                self.form is None
                and self.preflight is not None
                and self.execution is not None
                and any(self.execution.request is item for item in self.preflight.requests)
                and self.form_fingerprint == self.preflight.form.fingerprint
            )
        if (not valid or (self.action not in {StitchOwnerAction.REOPEN, StitchOwnerAction.FRAME_READ, StitchOwnerAction.METADATA} and self.artifact_path)
            or (self.action is not StitchOwnerAction.FRAME_READ and self.frame_request is not None)
            or (self.action is not StitchOwnerAction.METADATA and (self.metadata_payload is not None or self.source_root is not None))
            or (self.action is not StitchOwnerAction.RUN and self.workers != 1)
            or (self.action is not StitchOwnerAction.RUN and self.angular_support is not None)):
            raise TypeError("Stitch worker command fields disagree")
        if self.angular_support is not None:
            from xrd_tools.analysis.angular_support import AngularSupportPolicy
            if type(self.angular_support) is not AngularSupportPolicy:
                raise TypeError("a Run's angular support policy must be an AngularSupportPolicy")
        if self.export_paths and self.action not in {StitchOwnerAction.REOPEN, StitchOwnerAction.RUN,
                StitchOwnerAction.RETRY_CLEANUP, StitchOwnerAction.RETRY_VERIFICATION}:
            raise TypeError("only Run or explicit Append may publish XYE companions")
        if self.export_project_root is not None and (
                type(self.export_project_root) is not str or not self.export_paths
                or self.action is not StitchOwnerAction.REOPEN):
            raise TypeError("an export Project is carried only for an Append reopen")


PreflightRunner = Callable[[StitchToolForm], StitchToolPreflight]
ExecutionFactory = Callable[..., StitchOperationExecution]


class StitchToolOwner:
    """Own one worker, one prepared request, and exact finalization retries.

    Editing a form never mutates or silently replaces an accepted preflight.
    It only makes that preflight stale, so :meth:`begin_run` refuses until a new
    preflight is delivered.  Cleanup and verification retries always target the
    retained :class:`StitchOperationExecution`; they never reconstruct a request
    or replay science.
    """

    def __init__(
        self,
        *,
        coordinator=None,
        preflight_runner: PreflightRunner = prepare_stitch_tool,
        execution_factory: ExecutionFactory = StitchOperationExecution,
        join_timeout: float = 0.0,
    ) -> None:
        if not callable(preflight_runner) or not callable(execution_factory):
            raise TypeError("Stitch owner adapters must be callable")
        self._coordinator = coordinator
        self._preflight_runner = preflight_runner
        self._execution_factory = execution_factory
        self._worker = SingleWorkerOwner(self._run_command, join_timeout=join_timeout)
        self._lock = Lock()
        self._form: StitchToolForm | None = None
        self._form_revision = 0
        self._prepared: StitchToolPreflight | None = None
        self._prepared_revision: int | None = None
        self._execution: StitchOperationExecution | None = None
        self._execution_preflight: StitchToolPreflight | None = None
        self._execution_form_revision: int | None = None
        self._execution_export_paths: tuple[str, ...] = ()
        self._last_result: StitchOperationResult | None = None
        self._finalization = StitchOwnerFinalization.NONE
        self._active_identity: OperationIdentity | None = None
        self._active_action: StitchOwnerAction | None = None
        self._closing = False
        self._clean_receipt: CloseReceipt | None = None

    def __copy__(self):
        raise TypeError("Stitch tool owner is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("Stitch tool owner is not copyable")

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._active_identity is not None

    @property
    def form(self) -> StitchToolForm | None:
        with self._lock:
            return self._form

    @property
    def prepared(self) -> StitchToolPreflight | None:
        with self._lock:
            return self._prepared

    @property
    def prepared_stale(self) -> bool:
        with self._lock:
            return self._prepared is not None and not self._prepared.is_current(
                self._form
            )

    @property
    def finalization(self) -> StitchOwnerFinalization:
        with self._lock:
            return self._finalization

    @property
    def last_result(self) -> StitchOperationResult | None:
        with self._lock:
            return self._last_result

    @property
    def current_identity(self) -> OperationIdentity | None:
        with self._lock:
            return self._active_identity

    def set_form(self, form: StitchToolForm) -> bool:
        """Set current form and report whether an accepted preflight is stale."""

        if type(form) is not StitchToolForm:
            raise TypeError("Stitch owner form must be exact StitchToolForm")
        with self._lock:
            if self._closing:
                return False
            changed = (
                self._form is None
                or self._form.fingerprint != form.fingerprint
            )
            revoked = changed and self._prepared is not None
            self._form = form
            if changed:
                self._form_revision += 1
                # A transition permanently revokes prior run authority.  A
                # later A -> B -> A bounce must require a fresh preflight even
                # though A's content fingerprint is identical.
                self._prepared = None
                self._prepared_revision = None
            return revoked

    def _begin_locked(
        self,
        command: _WorkerCommand,
        *,
        allow_closing: bool = False,
    ) -> OperationIdentity | None:
        if (
            (self._closing and not allow_closing)
            or self._active_identity is not None
        ):
            return None
        if command.action is StitchOwnerAction.RUN:
            request = command.execution.request
            identity = self._worker.begin(
                command,
                run_log=OperationRunLog("Stitch", str(request.module.output.target), _run_log_start,
                                        _run_log_finish, self._run_failure_message),
            )
        else:
            identity = self._worker.begin(command)
        if identity is None:
            return None
        self._active_identity = identity
        self._active_action = command.action
        return identity

    @staticmethod
    def _run_failure_message(update) -> str | None:
        terminal = update.terminal
        outcome = None if terminal is None else terminal.payload
        if (type(outcome) is not StitchOwnerOutcome or outcome.kind is not StitchOwnerOutcomeKind.RESULT
                or outcome.result is None or outcome.result.terminal.disposition is not ModuleDisposition.FAILED):
            return None
        result_terminal = outcome.result.terminal
        return result_terminal.code + (f": {result_terminal.diagnostic}" if result_terminal.diagnostic else "")

    def retire_live_preflight(self, handoff):
        with self._lock:
            prepared = self._prepared
            requests = () if prepared is None else prepared.requests
            if any(getattr(request, "live_handoff", None) is handoff for request in requests):
                self._prepared = None
                self._prepared_revision = None

    def revoke_preflight(self) -> None:
        """Reject any prepared or still-capturing request after an input refusal."""
        with self._lock:
            self._form_revision += 1
            self._prepared = None
            self._prepared_revision = None

    def begin_preflight(self, *, live_handoff=None, planned_output=None) -> OperationIdentity | None:
        """Prepare the form: every output, Live's one handoff, or a finite Run's one ``planned_output`` at its
        turn (``plan_stitch_tool``'s, prepared alone; the prepared requests then hold that output only)."""
        with self._lock:
            if (
                self._form is None
                or self._finalization is not StitchOwnerFinalization.NONE
            ):
                return None
            command = _WorkerCommand(
                StitchOwnerAction.PREFLIGHT,
                self._form.fingerprint,
                self._form_revision,
                form=self._form, live_handoff=live_handoff, planned_output=planned_output,
            )
            identity = self._begin_locked(command)
            if identity is not None:
                # A re-preflight revokes the previous request immediately.  A
                # failed source/geometry recapture for the same form fingerprint
                # must never leave the older exact-object request runnable.
                self._prepared = None
                self._prepared_revision = None
            return identity

    def begin_reopen(self, path: str | Path, *, export_paths: tuple[str, ...] = ()) -> OperationIdentity | None:
        """Read one saved result on this owner's worker without run authority.

        The strict reader detaches arrays and closes its handles. Reopening does
        not reconstruct a source, preflight, execution or output transaction.
        Explicit Append may additionally request XYE companions from saved profiles.
        """
        shown = str(Path(path).expanduser().absolute())
        if not str(path).strip() or "\0" in shown:
            raise ValueError("a saved Stitch result path is required")
        with self._lock:
            if self._finalization is not StitchOwnerFinalization.NONE:
                return None
            return self._begin_locked(_WorkerCommand(
                StitchOwnerAction.REOPEN, shown, max(1, self._form_revision),
                artifact_path=shown,
                export_paths=export_paths,
                export_project_root=self._form.project_root if export_paths and self._form is not None else None,
            ))

    def begin_frame_read(self, payload, frame_index, *, scan=None, source_root=None, full_raw=False, scientific=False):
        """Hydrate only a selected contributor on the existing serial worker."""
        request = _FrameReadRequest(payload, frame_index, scan,
                                    None if source_root is None else str(source_root), full_raw, scientific)
        path = payload.inspection.path
        with self._lock:
            if self._finalization is not StitchOwnerFinalization.NONE:
                return None
            return self._begin_locked(_WorkerCommand(
                StitchOwnerAction.FRAME_READ, path, max(1, self._form_revision),
                artifact_path=path, frame_request=request,
            ))

    def begin_metadata(self, payload, *, source_root=None):
        """Read contributing-source tables on the same serial, closeable worker."""
        path = payload.inspection.path
        with self._lock:
            if self._finalization is not StitchOwnerFinalization.NONE:
                return None
            return self._begin_locked(_WorkerCommand(
                StitchOwnerAction.METADATA, path, max(1, self._form_revision),
                artifact_path=path, metadata_payload=payload,
                source_root=None if source_root is None else str(source_root),
            ))

    def begin_run(self, job_index: int = 0, workers: int = 1, *, export_paths: tuple[str, ...] = (),
                  angular_support: Any = None, live_append=False) -> OperationIdentity | None:
        """Run the prepared output ``job_index`` with ``workers`` frame workers (the run bar's Cores) and the
        page's frozen “Record angular coverage” policy (``angular_support``; None: the default)."""
        if type(workers) is not int or workers < 1:
            raise TypeError("Stitch workers must be a positive int")
        with self._lock:
            preflight = self._prepared
            if (
                preflight is None
                or not preflight.is_current(self._form)
                or self._prepared_revision != self._form_revision
                or self._finalization is not StitchOwnerFinalization.NONE
                or type(job_index) is not int or not 0 <= job_index < len(preflight.requests)
            ):
                return None
            request = preflight.requests[job_index]
            execution = self._execution_factory(
                request, coordinator=self._coordinator
            )
            if (
                type(execution) is not StitchOperationExecution
                or execution.request is not request
            ):
                raise TypeError(
                    "execution factory must return the exact prepared Stitch execution"
                )
            command = _WorkerCommand(
                StitchOwnerAction.RUN,
                preflight.form.fingerprint,
                self._prepared_revision,
                preflight=preflight,
                execution=execution, live_append=live_append,
                workers=workers,
                export_paths=export_paths,
                angular_support=angular_support,
            )
            identity = self._begin_locked(command)
            if identity is not None:
                # Install before the worker can deliver a pending-finalization
                # terminal.  The execution, not an exception wrapper, is owner.
                self._execution = execution
                self._execution_preflight = preflight
                self._execution_form_revision = self._prepared_revision
                self._execution_export_paths = export_paths
                self._last_result = None
            return identity

    def _retry_command_locked(
        self,
        action: StitchOwnerAction,
        finalization: StitchOwnerFinalization,
        *,
        allow_closing: bool = False,
    ) -> OperationIdentity | None:
        preflight = self._execution_preflight
        execution = self._execution
        form_revision = self._execution_form_revision
        if (
            self._finalization is not finalization
            or preflight is None
            or execution is None
            or form_revision is None
            or not any(execution.request is item for item in preflight.requests)
        ):
            return None
        command = _WorkerCommand(
            action,
            preflight.form.fingerprint,
            form_revision,
            preflight=preflight,
            execution=execution,
            export_paths=self._execution_export_paths,
        )
        return self._begin_locked(command, allow_closing=allow_closing)

    def begin_retry_cleanup(self) -> OperationIdentity | None:
        with self._lock:
            return self._retry_command_locked(
                StitchOwnerAction.RETRY_CLEANUP,
                StitchOwnerFinalization.CLEANUP_PENDING,
            )

    def begin_retry_verification(self) -> OperationIdentity | None:
        with self._lock:
            return self._retry_command_locked(
                StitchOwnerAction.RETRY_VERIFICATION,
                StitchOwnerFinalization.VERIFICATION_PENDING,
            )

    def cancel(self) -> bool:
        """Request cooperative cancellation of science exactly once."""

        with self._lock:
            identity = self._active_identity
            live_preflight = (self._active_action is StitchOwnerAction.PREFLIGHT
                              and identity is not None and identity.request.live_handoff is not None)
            if not live_preflight and self._active_action not in {StitchOwnerAction.RUN, StitchOwnerAction.METADATA}:
                return False
        return identity is not None and self._worker.cancel(identity)

    def _run_command(self, request, cancel, publish):
        if type(request) is not _WorkerCommand:
            raise TypeError("Stitch worker requires one exact command")
        if request.action is StitchOwnerAction.METADATA:
            publish("metadata", 0, 1)
            metadata = read_stitch_metadata(request.metadata_payload,
                source_root=request.source_root, cancel_token=cancel)
            publish("metadata", 1, 1)
            return StitchOwnerOutcome(StitchOwnerOutcomeKind.METADATA,
                metadata=metadata, artifact_path=request.artifact_path)
        if request.action is StitchOwnerAction.FRAME_READ:
            selected = request.frame_request
            publish("raw-frame", 0, 1)
            view = (read_stitch_contributor_view(selected.payload, selected.frame_index,
                scan=selected.scan, source_root=selected.source_root, cancel_token=cancel)
                if selected.scientific else read_contributing_frame_view(request.artifact_path, selected.frame_index,
                scan=selected.scan, source_root=selected.source_root, full_raw=selected.full_raw,
                artifact_payload=selected.payload))
            if not selected.scientific and view.raw is not None:
                view = replace(view, raw=stitch_contributor_raw_preview(selected.payload, view.raw,
                    selected.frame_index, scan=selected.scan, source_root=selected.source_root))
            publish("raw-frame", 1, 1)
            return StitchOwnerOutcome(StitchOwnerOutcomeKind.FRAME_READ,
                frame_view=view, artifact_path=request.artifact_path)
        if request.action is StitchOwnerAction.REOPEN:
            publish("reopen", 0, 1)
            payload = read_analysis_artifact(request.artifact_path)
            if payload.kind not in {AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.STITCH_2D}:
                raise ValueError("not a Stitch result")
            if payload.kind is AnalysisArtifactKind.STITCH_2D and payload.profile is None:
                raise ValueError("an older Stitch 2D file, without I(q) beside its map: stitch it again")
            publish("reopen", 1, 1)
            project = None if request.export_project_root is None else Path(request.export_project_root).resolve()
            return StitchOwnerOutcome(
                StitchOwnerOutcomeKind.REOPENED,
                payload=payload, artifact_path=request.artifact_path,
                finalization_message=(
                    self._export_xyes(payload, request.export_paths, project_root=project) if request.export_paths else ""
                ),
            )
        if request.action is StitchOwnerAction.PREFLIGHT:
            from xrd_tools.analysis.live_scans import capture_live_assets

            publish("preflight", 0, 1)
            from xrd_tools.io.spec import spec_capture_scope
            with (spec_capture_scope() if request.live_handoff is not None else nullcontext()):
                assets = capture_live_assets(request.form, request.live_handoff)
                try:
                    preflight = self._preflight_runner(request.form,
                        **({} if request.live_handoff is None else {"live_handoff": request.live_handoff, "cancel_token": cancel}),
                        **({} if request.planned_output is None else {"planned_output": request.planned_output}))
                except InterruptedError as error:
                    raise OperationCancelled("Live stopped") from error
                except (ValueError, OSError) as error:
                    if request.live_handoff is None:
                        raise
                    return StitchOwnerOutcome(StitchOwnerOutcomeKind.LIVE_REFUSED,
                        finalization_message=str(error), refusal_code=getattr(error, "code",
                            "LIVE_ACCESS_UNAVAILABLE" if isinstance(error, OSError) else "STITCH_PREFLIGHT_REFUSED"),
                        live_blocked_target=getattr(error, "live_blocked_target", None), live_assets=assets)
            if type(preflight) is not StitchToolPreflight:
                raise TypeError("preflight adapter returned an invalid value")
            if preflight.form.fingerprint != request.form_fingerprint:
                raise ValueError("preflight adapter changed the form identity")
            if assets is not None:
                for prepared_request in preflight.requests:
                    object.__setattr__(prepared_request, "live_assets", assets)
            publish("preflight", 1, 1)
            return StitchOwnerOutcome(
                StitchOwnerOutcomeKind.PREFLIGHT_READY,
                preflight=preflight,
            )
        execution = request.execution
        if execution is None:
            raise TypeError("Stitch execution command lost its owner")
        try:
            if request.action is StitchOwnerAction.RUN:
                if getattr(execution.request, "live_handoff", None) is not None:
                    from xrd_tools.analysis.live_scans import (
                        LiveHandoffChanged, LiveOutputChanged, require_current_handoff, require_live_target,
                    )

                    if cancel.is_set():
                        raise OperationCancelled("Live stopped")
                    try:
                        if request.live_append:
                            require_current_handoff(execution.request.live_handoff, cancelled=cancel.is_set)
                        require_live_target(execution.request)
                    except InterruptedError as error:
                        raise OperationCancelled("Live stopped") from error
                    except (LiveHandoffChanged, LiveOutputChanged) as error:
                        return StitchOwnerOutcome(StitchOwnerOutcomeKind.LIVE_REFUSED,
                            finalization_message=str(error), refusal_code=error.code,
                            live_blocked_target=getattr(error, "live_blocked_target", None))
                    if request.live_append:
                        if cancel.is_set():
                            raise OperationCancelled("Live stopped")
                        return StitchOwnerOutcome(StitchOwnerOutcomeKind.LIVE_APPEND)
                if request.preflight.form.source_selection is not None:
                    from .stitch_native_values import create_native_output_directory
                    create_native_output_directory(execution.request)
                # the page's frozen “Record angular coverage” policy, when it gave one (None: the run's default)
                support = {} if request.angular_support is None else {"angular_support": request.angular_support}
                result = execution.run(
                    cancel_token=cancel,
                    progress_callback=lambda progress: publish(
                        progress.stage, progress.completed, progress.total
                    ),
                    workers=request.workers,
                    **support,
                )
            elif request.action is StitchOwnerAction.RETRY_CLEANUP:
                publish("cleanup", 0, 1)
                result = execution.retry_cleanup()
                publish("cleanup", 1, 1)
            elif request.action is StitchOwnerAction.RETRY_VERIFICATION:
                publish("verification", 0, 1)
                result = execution.retry_verification()
                publish("verification", 1, 1)
            else:  # pragma: no cover - exact enum exhaustiveness fence
                raise RuntimeError("unknown Stitch owner action")
        except StitchOperationCleanupPending as error:
            if error.execution is not execution:
                raise RuntimeError("cleanup exception changed Stitch execution owner")
            return StitchOwnerOutcome(
                StitchOwnerOutcomeKind.CLEANUP_PENDING,
                finalization_message=str(error),
            )
        except StitchOperationVerificationError as error:
            if error.execution is not execution:
                raise RuntimeError(
                    "verification exception changed Stitch execution owner"
                )
            return StitchOwnerOutcome(StitchOwnerOutcomeKind.VERIFICATION_PENDING)
        if type(result) is not StitchOperationResult or result.request is not execution.request:
            raise TypeError("Stitch execution returned an invalid result")
        warning = (self._export_xyes(
                       result.payload, request.export_paths, project_root=Path(result.request.manifest.project_root))
                   if result.terminal.disposition is ModuleDisposition.COMMITTED else "")
        return StitchOwnerOutcome(StitchOwnerOutcomeKind.RESULT, result=result, finalization_message=warning)

    @staticmethod
    def _export_xyes(payload, paths, *, project_root):
        """Companion errors do not revoke the already committed scientific result."""
        warnings = []
        for path in dict.fromkeys((payload.inspection.path, *paths)):
            try:
                selected = payload if path == payload.inspection.path else read_analysis_artifact(path)
                write_stitch_xye(selected, project_root=project_root)
            except Exception as error:
                warnings.append(f"XYE_EXPORT_FAILED: {Path(path).name}: {error}")
        return " · ".join(warnings)

    def _adopt(self, raw_update) -> StitchOwnerUpdate:
        identity = raw_update.identity
        command = identity.request
        if type(command) is not _WorkerCommand:
            raise RuntimeError("Stitch worker identity lost its exact command")
        with self._lock:
            stale = command.action not in {StitchOwnerAction.REOPEN, StitchOwnerAction.FRAME_READ, StitchOwnerAction.METADATA} and (
                self._form is None
                or self._form.fingerprint != command.form_fingerprint
                or self._form_revision != command.form_revision
            )
            if raw_update.progress is not None:
                return StitchOwnerUpdate(
                    identity,
                    command.action,
                    progress=raw_update.progress,
                    stale=stale,
                )
            terminal = raw_update.terminal
            if terminal is None:
                raise RuntimeError("Stitch worker update has no terminal")
            outcome = terminal.payload
            if terminal.status is OperationTerminalStatus.RETURNED:
                if type(outcome) is not StitchOwnerOutcome:
                    raise RuntimeError("Stitch worker terminal payload is invalid")
                if outcome.kind is StitchOwnerOutcomeKind.PREFLIGHT_READY:
                    if not stale:
                        self._prepared = outcome.preflight
                        self._prepared_revision = command.form_revision
                elif outcome.kind is StitchOwnerOutcomeKind.LIVE_APPEND or outcome.kind is StitchOwnerOutcomeKind.LIVE_REFUSED:
                    self._execution = None
                    self._execution_preflight = None
                    self._execution_form_revision = None
                elif outcome.kind is StitchOwnerOutcomeKind.RESULT:
                    self._last_result = outcome.result
                    self._execution = None
                    self._execution_preflight = None
                    self._execution_form_revision = None
                    self._execution_export_paths = ()
                    self._finalization = StitchOwnerFinalization.NONE
                elif outcome.kind is StitchOwnerOutcomeKind.CLEANUP_PENDING:
                    self._finalization = StitchOwnerFinalization.CLEANUP_PENDING
                elif outcome.kind is StitchOwnerOutcomeKind.VERIFICATION_PENDING:
                    self._finalization = StitchOwnerFinalization.VERIFICATION_PENDING
            elif command.action is StitchOwnerAction.RETRY_CLEANUP:
                # An unexpected adapter failure does not transfer or abandon
                # exact cleanup authority.  A later retry still targets the
                # same execution and never replays science.
                self._finalization = StitchOwnerFinalization.CLEANUP_PENDING
            elif command.action is StitchOwnerAction.RETRY_VERIFICATION:
                self._finalization = StitchOwnerFinalization.VERIFICATION_PENDING
            else:
                self._execution = None
                self._execution_preflight = None
                self._execution_form_revision = None
                self._execution_export_paths = ()
                self._finalization = StitchOwnerFinalization.NONE
            self._active_identity = None
            self._active_action = None
            return StitchOwnerUpdate(
                identity,
                command.action,
                terminal_status=terminal.status,
                outcome=(
                    outcome
                    if terminal.status is OperationTerminalStatus.RETURNED
                    else None
                ),
                failure_module=terminal.failure_module,
                failure_type=terminal.failure_type,
                failure_message=terminal.failure_message,
                stale=stale,
            )

    def _poll_active(self) -> StitchOwnerUpdate | None:
        with self._lock:
            identity = self._active_identity
        if identity is None:
            return None
        raw = self._worker.poll(identity)
        if raw is None:
            return None
        return self._adopt(raw)

    def poll(self) -> StitchOwnerUpdate | None:
        """Deliver latest progress or one terminal for the active command."""

        with self._lock:
            if self._closing:
                return None
        return self._poll_active()

    def close(self) -> CloseReceipt:
        """Cancel, drain/adopt the terminal, and retry owned cleanup before seal."""

        with self._lock:
            if self._clean_receipt is not None:
                return self._clean_receipt
            self._closing = True
            identity = self._active_identity
            action = self._active_action
        if identity is not None and action in {StitchOwnerAction.RUN, StitchOwnerAction.METADATA}:
            self._worker.cancel(identity)
        # Crucially poll before SingleWorkerOwner.close().  Its close seals
        # polling and retires terminal payloads; doing that first could discard
        # the only signal that the exact execution still owns retryable cleanup.
        self._poll_active()
        with self._lock:
            if self._active_identity is not None:
                return CloseReceipt(PageCleanup.PENDING, "stitch-operation")
            if self._finalization is StitchOwnerFinalization.CLEANUP_PENDING:
                started = self._retry_command_locked(
                    StitchOwnerAction.RETRY_CLEANUP,
                    StitchOwnerFinalization.CLEANUP_PENDING,
                    allow_closing=True,
                )
                if started is None:
                    return CloseReceipt(
                        PageCleanup.PENDING, "stitch-cleanup-retry"
                    )
                return CloseReceipt(PageCleanup.PENDING, "stitch-cleanup-retry")
            if self._finalization is StitchOwnerFinalization.VERIFICATION_PENDING:
                started = self._retry_command_locked(
                    StitchOwnerAction.RETRY_VERIFICATION,
                    StitchOwnerFinalization.VERIFICATION_PENDING,
                    allow_closing=True,
                )
                if started is None:
                    return CloseReceipt(
                        PageCleanup.PENDING, "stitch-verification-retry"
                    )
                return CloseReceipt(
                    PageCleanup.PENDING, "stitch-verification-retry"
                )
        receipt = self._worker.close()
        if receipt.status is PageCleanup.PENDING:
            return receipt
        with self._lock:
            if self._clean_receipt is None:
                self._clean_receipt = receipt
            return self._clean_receipt


__all__ = [
    "StitchOwnerAction",
    "StitchOwnerFinalization",
    "StitchOwnerOutcome",
    "StitchOwnerOutcomeKind",
    "StitchOwnerUpdate",
    "StitchToolOwner",
]
