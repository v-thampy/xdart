# -*- coding: utf-8 -*-
"""The headless :class:`ScanSession` + its immutable event types.

``ScanSession`` wraps a streaming ``ReductionSession`` and a ``ReductionSink``.
The user's sink is wrapped in an internal event-emitting decorator
(:class:`_EventSink`) that forwards every hook the engine probes
(``begin``/``write``/``replace``/``finish``/``abort``/``worker_process``/
``flush``) and, after each ``write``/``replace``, fires ``on_frame_completed``
on the session's single writer thread — preserving the HDF5 single-writer
invariant (ADR-0004 §1).

Threading (ADR-0004): ``on_frame_completed`` and the completion-side
``on_progress`` fire on the WRITER thread; ``on_state_change`` and the
submit-side ``on_progress`` fire on the caller thread.  A callback that raises
is caught + logged — a listener can never kill the writer (the T0-7/S1
false-success trap).  A Qt bridge marshals ``on_frame_completed`` via a
``QueuedConnection``.

This module is Qt-free (numpy only via the result containers).  Per ADR-0005's
refinement of ADR-0004 §4, the *persist-before-evict* bookkeeping now lives here:
the optional ``record_store`` is upserted after each sink ``write``, and a
buffering sink marks its records persisted from ``flush`` (see :class:`ScanSession`).
Only the Qt/file-handle flush *action* and the ``FlushPolicy`` *timing* remain
xdart-adapter concerns; the session exposes ``flush`` as a contract pass-through to
the sink.

H10-C1: the session composes a :class:`~xrd_tools.session.stage_accounting.
StageLedger` — the typed stage-accounting authority (accepted / completed /
written / persisted / durable as identity sets, §4.1 of the H10 handoff).
Acceptance is admitted from INSIDE the engine's ``submit`` (the narrow
``accept_cb`` seam), the instant acceptance becomes irreversible and before
its ACCEPTED decision opens worker and writer, so no write or completion can
ever publish work the ledger has not yet accepted; the ledger mints that
submission's per-label ``attempt_revision`` there.  Typed compute outcomes
arrive through the engine's per-item
:class:`~xrd_tools.reduction.FrameOutcomeReceipt` carrying the same attempt
identity (so a failed sink write stays distinguishable from a failed compute,
and an older overlapping attempt cannot overwrite a newer one's state), and
``written`` is recorded when the top-level sink hook returns.  Persistence /
durability advance only on explicit target-qualified receipts delivered to
:attr:`ScanSession.accounting` by the flush-boundary owner.
``frames_submitted``/``frames_completed`` are DERIVED compatibility
projections of the ledger's identity facts — distinct accepted labels and
distinct labels ever successfully written — never independent counters.
``FrameEvent.generation`` stays a render-staleness stamp, excluded from every
accounting identity.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from xrd_tools.core import DEFAULT_MODE_KEY, FrameRecord, FrameView
from xrd_tools.core.containers import IntegrationResult1D, IntegrationResult2D
from xrd_tools.io import (
    AppendDecision,
    AppendIntent,
    FiniteArtifactDisposition,
    FiniteArtifactPublicationHeld,
    FiniteArtifactResult,
)
from xrd_tools.reduction import (
    Frame,
    FrameOutcome,
    FrameOutcomeReceipt,
    NexusTerminalDisposition,
    NexusTerminalResult,
    ReductionPlan,
    ReductionResult,
    ReductionSession,
    StrictPolicy,
    bind_dynamic_output_sink,
)
from xrd_tools.reduction.core import (
    WriterBatchSettlementReceipt,
    _cancel_requested,
    _request_cancel,
    _worker_process_requires_corrected_image,
    companion_modes_2d,
)
from .dynamic_accounting import (
    DynamicAttemptState,
    DynamicBatchSettlementReceipt,
    DynamicRunAccounting,
    DynamicRunState,
)
from .frame_record_store import FrameRecordStore
from .readiness import frame_ring_wavelengths
from .policy import (SessionPolicy, _int, requirements_from,
                     resolve_session_policy)
from .stage_accounting import (
    ItemDisposition, ResultMode, StageLedger, StageReceipt, StageSnapshot,
    freeze_target_map)

logger = logging.getLogger(__name__)
_ATTEMPT_MISSING = object()
_EXTERNAL_PUBLICATION_CLAIM = object()


class ExternalPublicationSeal:
    """Opaque one-session authority for settling an immutable publication."""

    __slots__ = ("_session",)

    def __init__(self, session: "ScanSession", claim: object) -> None:
        if claim is not _EXTERNAL_PUBLICATION_CLAIM:
            raise TypeError("external publication seals are session-owned")
        self._session = session

    def __copy__(self):
        raise TypeError("external publication seal is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("external publication seal is not copyable")

    def __reduce__(self):
        raise TypeError("external publication seal is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("external publication seal is not serializable")


class _StageBoundaryFacade:
    """The PRIVATE stage boundary a sink binds to; the session stays sole owner."""
    __slots__ = ("_session",)
    def __init__(self, session: "ScanSession") -> None:
        self._session = session
    def targets_for(self, mode: ResultMode) -> frozenset[str]:
        return self._session.accounting.targets_by_mode.get(mode, frozenset())
    def capture_receipt(self, label: int, mode: ResultMode,
                        target: str) -> StageReceipt:
        return self._session.accounting.receipt(label, mode, target)
    def commit_durable(self, receipts: Iterable[StageReceipt]) -> None:
        self._session.record_durable(receipts)
    def commit_publication_drop(self, label: int, mode: ResultMode,
                                expected_revision: int) -> None:
        self._session.record_publication_dropped(
            label, mode, expected_revision=expected_revision)


# ── immutable events ────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class FrameEvent:
    """One frame finished reducing (ADR-0003: one primary result per dimension
    + the mode it was computed under, plus any DECLARED companion 2-D results
    computed from the same conditioned frame).  Immutable; built from the
    engine's ``FrameReduction``."""

    frame_index: int
    mode_key: Any                      # GI (mode_1d, mode_2d) value tuple, or None
    result_1d: IntegrationResult1D | None
    result_2d: IntegrationResult2D | None
    metadata: Mapping[str, Any]
    generation: int                    # caller-owned stale-render stamp (ADR-0004 §2)
    timestamp: float                   # wall-clock completion (time.time())
    #: Declared companion 2-D results by mode key; ``None`` for a one-mode run.
    extra_results_2d: Mapping[str, IntegrationResult2D] | None = None


@dataclass(frozen=True, slots=True)
class CheckpointRecoveryEvent:
    labels: tuple[int, ...]
@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """Absolute (not delta) progress counts; may fire from two threads, so
    consumers treat it as idempotent."""

    submitted: int
    completed: int
    total: int | None


@dataclass(frozen=True, slots=True)
class StateChangeEvent:
    """Run-state transition (fires on the caller thread)."""

    is_running: bool
    is_paused: bool


# ── internal sink decorator ───────────────────────────────────────────────────

class _EventSink:
    """Wrap the user's sink: forward every probed hook, and after each
    ``write``/``replace`` fire the completion callback on the writer thread.

    Forwarding the *optional* hooks (``replace``/``abort``/``worker_process``/
    ``flush``) and the worker corrected-image capability is essential — defining
    hooks unconditionally would otherwise make the engine treat a plain sink as
    replace/abort-capable, while dropping the capability would restore a
    discarded full-frame copy.  Each forwards only when the inner sink provides
    the corresponding hook.
    """

    def __init__(self, inner, on_completed: Callable[[Frame, Any], None], *,
                 defer_terminal: bool = False) -> None:
        self._inner = inner
        self._on_completed = on_completed
        self._defer_terminal = bool(defer_terminal)
        self.writer_batch_size = getattr(inner, "writer_batch_size", 1)
        worker_process = getattr(inner, "worker_process", None)
        if callable(worker_process):
            self.worker_process = worker_process
            self.worker_process_requires_corrected_image = (
                _worker_process_requires_corrected_image(inner)
            )

    def begin(self, scan, plan) -> None:
        if self._inner is not None:
            self._inner.begin(scan, plan)

    @property
    def recorded_angular_support(self):
        """The wrapped output's recorded coverage choice (COVERAGE-SUPPORT-20261013 contract B)."""
        return getattr(self._inner, "recorded_angular_support", None)

    def bind_angular_support(self, enabled: bool) -> None:
        bind = getattr(self._inner, "bind_angular_support", None)
        if callable(bind):
            bind(enabled)

    def write(self, frame, reduction) -> None:
        if self._inner is not None:
            self._inner.write(frame, reduction)

    def write_batch(self, items) -> None:
        inner_batch = getattr(self._inner, "write_batch", None)
        if callable(inner_batch):
            return inner_batch(items)
        for item in items:
            self.write(*item)

    def replace(self, frame, reduction) -> None:
        inner_replace = getattr(self._inner, "replace", None)
        if callable(inner_replace):
            inner_replace(frame, reduction)
        elif self._inner is not None:
            # No replace hook → the engine would have called write(); match it.
            self._inner.write(frame, reduction)

    def _post_write(self, frame, reduction) -> None:
        self._on_completed(frame, reduction)

    def _settle_deferred_publication_drops(self, frame, reduction) -> None:
        settle = getattr(self._inner, "_settle_deferred_publication_drops", None)
        if callable(settle):
            settle(frame, reduction)

    def finish(self, result):
        if self._defer_terminal or self._inner is None:
            return None
        return self._inner.finish(result)

    def abort(self, result):
        if self._defer_terminal:
            return None
        inner_abort = getattr(self._inner, "abort", None)
        if callable(inner_abort):
            return inner_abort(result)
        if self._inner is not None:
            return self._inner.finish(result)
        return None

    def flush(self, *, force: bool = False) -> None:
        f = getattr(self._inner, "flush", None)
        if callable(f):
            f(force=force)
            return
        # Interim: the xdart QtNexusSink still exposes the historical private
        # `_flush`; honour it until the bridge renames it (ADR-0004 §4).
        _f = getattr(self._inner, "_flush", None)
        if callable(_f):
            _f(force=force)


def _mode_key_from_plan(plan: ReductionPlan):
    """The GI sub-mode key (``(mode_1d, mode_2d)`` values) a result was computed
    under, or ``None`` for a standard scan — ADR-0003's per-completion mode tag."""
    gi = getattr(plan, "gi", None)
    if gi is None:
        return None
    m1 = getattr(gi, "mode_1d", None)
    m2 = getattr(gi, "mode_2d", None)
    return (getattr(m1, "value", m1), getattr(m2, "value", m2))


def _dimension_modes(mode_key: Any) -> tuple[str, str]:
    if isinstance(mode_key, tuple) and len(mode_key) == 2:
        m1, m2 = mode_key
        return str(m1 or DEFAULT_MODE_KEY), str(m2 or DEFAULT_MODE_KEY)
    return DEFAULT_MODE_KEY, DEFAULT_MODE_KEY


def _required_modes_from_plan(plan: ReductionPlan, mode_key: Any) -> tuple[ResultMode, ...]:
    """The run's frozen required result modes: one per integration dimension
    the plan declares, under the plan's (GI) mode keys."""
    mode_1d, mode_2d = _dimension_modes(mode_key)
    modes: list[ResultMode] = []
    if getattr(plan, "integration_1d", None) is not None:
        modes.append(ResultMode.one_d(mode_1d))
    if getattr(plan, "integration_2d", None) is not None:
        modes.append(ResultMode.two_d(mode_2d))
        modes.extend(ResultMode.two_d(mode) for mode in companion_modes_2d(plan))
    return tuple(modes)


def _executor_request(executor, executor_workers) -> tuple[int | None, bool]:
    """``(requested_workers, is_caller_pool)``.  An integer ``executor=N`` is a
    positive worker REQUEST; a caller pool must PROVE a positive capacity, fit
    the grant exactly, is never shut down, and two spellings must agree."""
    if executor_workers is not None:
        _int("executor_workers", executor_workers, low=1)
    if executor is None:
        return (None if executor_workers is None
                else int(executor_workers)), False
    if isinstance(executor, (int, float)):
        _int("executor", executor, low=1)
        if executor_workers is not None and int(executor_workers) != executor:
            raise ValueError(f"executor={executor} and executor_workers="
                             f"{executor_workers} must agree")
        return int(executor), False
    declared = getattr(executor, "_max_workers", None)
    if declared is not None and executor_workers is not None:
        _int("_max_workers", declared, low=1)
        if int(declared) != int(executor_workers):
            raise ValueError(f"_max_workers={declared} and executor_workers="
                             f"{executor_workers} must agree")
    if declared is None:
        declared = executor_workers
    if declared is None:
        raise ValueError(
            "a descriptor-managed source needs an external executor exposing a "
            "positive _max_workers, or an explicit executor_workers")
    return _int("caller pool capacity", declared, low=1), True


def required_result_modes(plan: ReductionPlan) -> tuple[ResultMode, ...]:
    return _required_modes_from_plan(plan, _mode_key_from_plan(plan))


def _frozen_extra_results(reduction):
    extras = getattr(reduction, "extra_results_2d", None)
    if not extras:
        return None
    return MappingProxyType({
        str(key): _freeze_result_arrays(result) for key, result in extras.items()
    })


def _freeze_result_arrays(result):
    """Mark a result's ndarray fields read-only IN PLACE (zero-copy) so a
    FrameEvent listener cannot retroactively corrupt the shared, already-written
    arrays (the completion fires AFTER the sink's write, and the event holds the
    SAME ndarray objects the sink stored — a listener writing into them would
    poison persisted/cached data).  This makes the "immutable event" contract
    real without the deep-copy that would defeat retain_products=False.  Returns
    the same object.  Defensive: skips anything not a writeable ndarray."""
    if result is None:
        return result
    for attr in ("radial", "azimuthal", "intensity", "sigma"):
        arr = getattr(result, attr, None)
        if isinstance(arr, np.ndarray) and arr.flags.writeable:
            try:
                arr.flags.writeable = False
            except (ValueError, AttributeError):
                pass  # a view that doesn't own its data / can't toggle — leave it
    return result


# ── the session ───────────────────────────────────────────────────────────────

class ScanSession:
    """Drive a streaming scan reduction by commands in / events out.

    Construction arms the underlying streaming ``ReductionSession`` (its writer
    thread starts + ``sink.begin`` runs), so :meth:`start` is an idempotent
    confirmation.  Feed frames with :meth:`submit`; consume results by
    registering :meth:`on_frame_completed`.  Always :meth:`finish` (or use it as
    a context manager) to drain the writer + finalize the sink.

    ``record_store`` is optional and dormant for existing callers.  When supplied,
    completed frame records are upserted after the sink write.  Set
    ``record_store_persisted_on_write=True`` ONLY for sinks whose ``write`` hook is
    itself durable (the frame is on disk when ``write`` returns).  Do NOT set it
    for a buffering sink — notably xdart's ``QtNexusSink``, whose ``write`` only
    stashes in memory and whose durable boundary is a separate ``flush``: marking
    persisted-on-write there would let heavy arrays be evicted before they are
    written (persist-before-evict violation).  Such a caller must instead call
    ``record_store.mark_persisted(labels)`` from its flush completion.

    ``obligations`` (H10-C1) declares the run's frozen output obligation /
    target identities (e.g. ``("nexus:/data/run42.nexus",)``) for the composed
    :attr:`accounting` ledger.  Persisted/durable state advances only on
    explicit :class:`~xrd_tools.session.stage_accounting.StageReceipt`\\ s for
    those targets; with no declared obligation nothing is ever reported
    durable (no vacuous recoverability claim).
    """

    @classmethod
    def new_accounting(cls, plan, targets_by_mode):
        return cls(plan, None, targets_by_mode=targets_by_mode,
                   _accounting_only=True).accounting

    def __init__(
        self,
        plan: ReductionPlan,
        source: Any,
        sink: Any = None,
        *,
        executor: Any | None = None,
        inflight_max: int | None = None,
        gi_freeze_mode: str | None = None,
        gi_freeze_cancelled: Any = None,
        cancel_token: Any | None = None,
        clear_frame_images: bool = False,
        record_store: FrameRecordStore | None = None,
        ring_geometry: Mapping | None = None,
        record_store_persisted_on_write: bool = False,
        strict: StrictPolicy | None = None,
        obligations: Iterable[str] = (),
        targets_by_mode: Mapping[ResultMode, Iterable[str]] | None = None,
        store_targets_by_mode: Mapping[ResultMode, Iterable[str]] | None = None,
        write_targets_by_mode: Mapping[ResultMode, Iterable[str]] | None = None,
        accounting: StageLedger | None = None,
        dynamic_accounting: DynamicRunAccounting | None = None,
        dynamic_nexus_checkpoint: bool = False,
        dynamic_nexus_checkpoint_threshold: int | None = None,
        policy: SessionPolicy | None = None,
        envelope_bytes: int | None = None,
        executor_workers: int | None = None,
        integrator_reuse: Any = None,
        growing: bool = False,
        remaining_frames: int | None = None,
        _dynamic_batch_settlement_authority_cb: (
            Callable[[DynamicBatchSettlementReceipt], None] | None
        ) = None,
        _accounting_only: bool = False,
    ) -> None:
        _cancel_requested(cancel_token)
        self._lock = threading.RLock()
        self._frame_cbs: list[Callable[[FrameEvent], None]] = []
        self._checkpoint_cbs: list[Callable[[CheckpointRecoveryEvent], None]] = []
        self._progress_cbs: list[Callable[[ProgressEvent], None]] = []
        self._state_cbs: list[Callable[[StateChangeEvent], None]] = []
        self._generation = 0
        self._mode_key = _mode_key_from_plan(plan)
        required = _required_modes_from_plan(plan, self._mode_key)
        if (
            dynamic_accounting is not None
            and type(dynamic_accounting) is not DynamicRunAccounting
        ):
            raise TypeError("dynamic_accounting must be an exact DynamicRunAccounting")
        if type(dynamic_nexus_checkpoint) is not bool:
            raise TypeError("dynamic_nexus_checkpoint must be an exact bool")
        if (
            dynamic_nexus_checkpoint_threshold is not None
            and type(dynamic_nexus_checkpoint_threshold) is not int
        ):
            raise TypeError("Nexus checkpoint threshold must be an exact int or None")
        if dynamic_nexus_checkpoint_threshold is not None:
            if dynamic_nexus_checkpoint_threshold < 1:
                raise ValueError("Nexus checkpoint threshold must be positive")
            if not dynamic_nexus_checkpoint:
                raise ValueError("Nexus checkpoint threshold requires checkpointing")
        if dynamic_nexus_checkpoint and dynamic_accounting is None:
            raise ValueError("Nexus checkpointing requires dynamic accounting")
        if _dynamic_batch_settlement_authority_cb is not None:
            if not callable(_dynamic_batch_settlement_authority_cb):
                raise TypeError(
                    "dynamic batch settlement authority must be callable"
                )
            if dynamic_accounting is None:
                raise ValueError(
                    "dynamic batch settlement authority requires dynamic accounting"
                )
        self._dynamic_batch_settlement_authority_cb = (
            _dynamic_batch_settlement_authority_cb
        )
        self._ring_geometry = ring_geometry
        # The one per-label rule a saved output's rings also use (BROWSE-REFERENCE-RINGS-20261013).
        self._ring_wavelengths = frame_ring_wavelengths(
            source.extra.get('energy_selection', {}) if ring_geometry is not None else {})
        if dynamic_accounting is not None and record_store_persisted_on_write:
            raise RuntimeError(
                "dynamic durable truth is owned only by the writer boundary"
            )
        self._dynamic_accounting = dynamic_accounting
        if dynamic_accounting is not None:
            if accounting is not None and accounting is not dynamic_accounting.ledger:
                raise ValueError(
                    "dynamic accounting must borrow the exact supplied StageLedger"
                )
            accounting = dynamic_accounting.ledger
        if accounting is None:
            self._accounting = StageLedger(
                required_modes=required,
                obligations=obligations,
                targets_by_mode=targets_by_mode,
            )
        else:
            if not isinstance(accounting, StageLedger):
                raise TypeError("accounting must be a StageLedger")
            if tuple(accounting.required_modes) != tuple(required):
                raise ValueError(
                    "accounting required modes must exactly match the plan")
            if targets_by_mode is None:
                declared = frozenset(str(target) for target in obligations)
                expected_targets = {mode: declared for mode in required}
            else:
                if tuple(obligations):
                    raise ValueError(
                        "a non-empty global obligations set cannot be combined "
                        "with an explicit targets_by_mode map")
                expected_targets = freeze_target_map(
                    "targets_by_mode", targets_by_mode, required)
            if dict(accounting.targets_by_mode) != dict(expected_targets):
                raise ValueError(
                    "accounting target map must exactly match the session")
            self._accounting = accounting
        if _accounting_only:
            return
        self._dynamic_nexus_sink = None
        self._dynamic_transactional_xye_sink = None
        self._dynamic_xye_only_continuation = False
        if dynamic_accounting is not None:
            binding = bind_dynamic_output_sink(sink)
            nexus = binding.nexus_sink
            transactional_xye = binding.transactional_xye_sink
            if nexus is not None:
                if nexus.allow_unbound_same_run and nexus.same_run_intent is None:
                    raise ValueError(
                        "dynamic ScanSession refuses unbound same-run adoption"
                    )
                if nexus.flush_every is not None:
                    raise ValueError("dynamic Nexus sink requires flush_every=None")
            if transactional_xye is not None:
                one_d = tuple(mode for mode in required if mode.kind == "1d")
                if len(one_d) != 1:
                    raise ValueError(
                        "dynamic transactional XYE requires exactly one 1-D mode"
                    )
            expected_targets = {}
            for mode in required:
                targets = []
                if nexus is not None:
                    targets.append(f"nexus:{nexus.path}")
                if transactional_xye is not None and mode.kind == "1d":
                    targets.append(transactional_xye.canonical_target)
                expected_targets[mode] = frozenset(targets)
            if (nexus is not None or transactional_xye is not None) and dict(
                self._accounting.targets_by_mode
            ) != expected_targets:
                raise ValueError(
                    "dynamic output targets must exactly match the bound sink graph"
                )
            sink = binding.sink
            self._dynamic_nexus_sink = nexus
            self._dynamic_transactional_xye_sink = transactional_xye
            self._dynamic_xye_only_continuation = (
                transactional_xye is not None and nexus is None
            )
        if dynamic_nexus_checkpoint and self._dynamic_nexus_sink is None:
            raise ValueError("Nexus checkpointing requires one exact dynamic Nexus sink")
        if dynamic_nexus_checkpoint and policy is None:
            raise ValueError("Nexus checkpointing requires one exact session policy")
        applicable = self._accounting.targets_by_mode
        self._store_targets = (
            applicable if store_targets_by_mode is None else
            freeze_target_map("store_targets_by_mode", store_targets_by_mode,
                              required, allow_empty=True, within=applicable))
        self._record_store_persisted_on_write = bool(record_store_persisted_on_write)
        if write_targets_by_mode is None:
            if self._record_store_persisted_on_write:
                raise ValueError(
                    "record_store_persisted_on_write=True must declare exactly one "
                    "applicable target per mode via write_targets_by_mode")
            self._write_targets: Mapping[ResultMode, frozenset[str]] = MappingProxyType({})
        elif not self._record_store_persisted_on_write:
            raise ValueError(
                "write_targets_by_mode is meaningless without "
                "record_store_persisted_on_write=True")
        else:
            self._write_targets = freeze_target_map(
                "write_targets_by_mode", write_targets_by_mode, required,
                allow_empty=False, exactly_one=True, within=applicable)
        # One projection lock; fixed order session -> ledger -> store.
        self._projection_lock = threading.RLock()
        self._blocked: dict[int, set[ResultMode]] = {}
        self._pending: dict[int, set[ResultMode]] = {}
        self._swept = False
        self._record_store = record_store
        self._perf_enabled = (
            bool(os.environ.get("XDART_PERF"))
            or os.environ.get("XDART_PERF_QUARTILES", "").strip() == "1"
        )
        self._perf_values: dict[str, float] = {}
        self._policy = policy
        allocation = self._resolve_resource_envelope(
            source, plan, executor, executor_workers, envelope_bytes,
            inflight_max)
        if allocation is not None:
            # The grants are the ACTUAL owned configuration, not report fields.
            inflight_max = allocation.reduction_inflight
            if executor is None or isinstance(executor, int):
                executor = allocation.workers
        self._dynamic_nexus_checkpoint_count = 0
        policy_checkpoint_threshold = (
            self._policy.flush.hard_threshold() if dynamic_nexus_checkpoint else None
        )
        if (
            dynamic_nexus_checkpoint_threshold is not None
            and dynamic_nexus_checkpoint_threshold > policy_checkpoint_threshold
        ):
            raise ValueError("Nexus checkpoint threshold exceeds the policy bound")
        self._dynamic_nexus_checkpoint_threshold = (
            dynamic_nexus_checkpoint_threshold or policy_checkpoint_threshold
        )
        self._user_sink = sink
        self._dynamic_boundary = (
            None if dynamic_accounting is None else dynamic_accounting.writer_boundary
        )
        self._dynamic_owner_token = object() if dynamic_accounting is not None else None
        self._dynamic_submit_token = None
        self._dynamic_stop_requested = False
        self._dynamic_frozen_result: ReductionResult | None = None
        self._dynamic_primary_error: BaseException | None = None
        self._dynamic_flush_error: BaseException | None = None
        self._dynamic_finish_seal = None
        self._dynamic_epoch_seal = None
        self._dynamic_epoch_anchor = None
        self._dynamic_settled_epoch_anchor = None
        self._dynamic_epoch_notified = False
        self._dynamic_epoch_nexus_promoted = False
        self._dynamic_terminal_nexus_promoted = False
        self._dynamic_epoch_drained = False
        self._dynamic_epoch_xye_handoff = None
        self._dynamic_finish_xye_handoff = None
        self._dynamic_finish_callback_kind = None
        self._terminal_result: NexusTerminalResult | None = None
        self._dynamic_graph_terminal_settled = False
        self._dynamic_terminal_settled = False
        self._dynamic_external_publication_pending = False
        self._dynamic_external_publication_seal = None
        self._dynamic_external_publication_result = None
        self._dynamic_external_publication_error = None
        self._dynamic_external_publication_transition = None
        self._dynamic_external_publication_boundary_settled = False
        self._dynamic_external_candidate_aborted = False
        self._dynamic_external_publication_lock = threading.RLock()
        self._terminal_state_emitted = False
        self._dynamic_extend_live = None
        self._dynamic_extension_owner = None
        self._dynamic_current_intent = None
        nexus = self._dynamic_nexus_sink
        prior_facade = None if nexus is None else nexus._session_facade
        if hasattr(sink, "bind_session"):
            sink.bind_session(
                self._dynamic_boundary
                if dynamic_accounting is not None
                else _StageBoundaryFacade(self)
            )
        event_sink = _EventSink(
            sink, self._on_completed, defer_terminal=False,
        )
        # Streaming + retain_products=False: per-frame results are delivered via
        # events (and persisted by a durable sink), so the session does not also
        # hoard every FrameReduction (the S2 ~14 GB-on-10k-frames trap).
        try:
            self._session = ReductionSession(
                plan,
                source,
                event_sink,
                execution="streaming",
                executor=executor,
                inflight_max=inflight_max,
                gi_freeze_mode=gi_freeze_mode,
                gi_freeze_cancelled=gi_freeze_cancelled,
                cancel_token=cancel_token,
                # Strictness policy (default loud, matching ReductionSession).  The GUI
                # GUI write path passes graceful() so a per-frame
                # degradation skips-and-defers instead of aborting the whole-scan save —
                # the streaming path's per-frame contract (B-1 regression fix).
                strict=strict if strict is not None else StrictPolicy.loud(),
                retain_products=False,
                # COVERAGE-SUPPORT-20261013 decision 6: the Run's frozen “Record angular coverage” policy
                angular_support=None if self._policy is None else self._policy.angular_support,
                # The writer nulls frame.image after each write so the source-array
                # reference doesn't pin ~18 MB/frame for the session's life (xdart's
                # PERF-3); a later consumer reloads via Frame.load_image.  Default
                # off — a notebook caller keeping the source frames opts in.
                clear_frame_images=clear_frame_images,
                # H10-C1: acceptance is admitted synchronously inside submit(), as
                # the last fallible step before ACCEPTED opens the worker and
                # writer (so `accepted` is never behind a completion), and per-item
                # compute outcomes
                # (success/failure/cancellation) feed the stage ledger from the
                # writer loop — never inferred from accepted-minus-written counts.
                accept_cb=self._on_accepted,
                outcome_cb=(
                    None if dynamic_accounting is not None else self._on_outcome
                ),
                outcome_authority_cb=(
                    self._on_dynamic_outcome
                    if dynamic_accounting is not None else None
                ),
                written_authority_cb=(
                    self._on_dynamic_written
                    if dynamic_accounting is not None else None
                ),
                batch_settled_authority_cb=(
                    self._on_dynamic_nexus_batch_settled
                    if self._dynamic_nexus_checkpoint_threshold is not None
                    else None
                ),
                batch_settlement_authority_cb=(
                    self._on_dynamic_batch_settled
                    if self._dynamic_batch_settlement_authority_cb is not None
                    else None
                ),
                integrator_reuse=integrator_reuse,
                growing=growing,
                remaining_frames=remaining_frames,
            )
        except BaseException as primary:
            try:
                if nexus is not None:
                    nexus.bind_session(prior_facade)
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        self._event_sink = event_sink
        try:
            if dynamic_accounting is not None and self._dynamic_nexus_sink is not None:
                capability = self._dynamic_nexus_sink._live_extension_capability()
                if capability is not None:
                    (
                        self._dynamic_extend_live,
                        self._dynamic_extension_owner,
                        self._dynamic_current_intent,
                    ) = capability
            if dynamic_accounting is not None:
                self._dynamic_boundary.bind_live_session(
                    self, self._dynamic_owner_token,
                )
        except BaseException as primary:
            try:
                try:
                    self._session._rollback_construction(primary)
                finally:
                    if nexus is not None:
                        nexus.bind_session(prior_facade)
                if nexus is not None:
                    terminal = nexus._terminal_result
                    if nexus._finite_candidate is not None:
                        writer = nexus._writer
                        if (
                            terminal is not None
                            or writer is not None
                            and writer.phase.value != "aborted"
                        ):
                            raise RuntimeError(
                                "construction cleanup did not abort finite candidate"
                            )
                    elif (
                        type(terminal) is not NexusTerminalResult
                        or terminal.disposition
                        is not NexusTerminalDisposition.ABORTED
                    ):
                        raise RuntimeError("construction cleanup did not abort Nexus")
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        if dynamic_accounting is not None:
            event_sink._defer_terminal = True
            if self._dynamic_nexus_sink is not None:
                self._dynamic_nexus_sink._defer_publication_drop_settlement = True

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "ScanSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Mirror ReductionSession.__exit__: never raise a fresh failure during an
        # exception unwind; surface the run failure only on a clean exit.
        self.finish(raise_on_failure=exc_type is None)

    def _resolve_resource_envelope(self, source, plan, executor,
                                   executor_workers, envelope_bytes,
                                   inflight_max):
        """The coordinated descriptor-backed path: descriptor -> requirements ->
        one policy -> bind the exact allocation, all BEFORE the sink hook, the
        ``ReductionSession`` or any read.  A materialized C1 ``Scan`` is not
        descriptor-managed, so its minimal duck is untouched."""
        bind = getattr(source, "bind_allocation", None)
        if not callable(bind):
            return None
        declared, caller_pool = _executor_request(executor, executor_workers)
        if inflight_max is not None:
            _int("inflight_max", inflight_max, low=1)
        descriptor = source.container_descriptor()
        shape, dtype = getattr(descriptor, "frame_shape", None), getattr(descriptor, "dtype", None)
        if type(shape) is not tuple or len(shape) != 2 or any(type(value) is not int or value <= 0 for value in shape) or not isinstance(dtype, np.dtype) or dtype.kind not in "iuf": raise ValueError("source descriptor shape/dtype must be exact supported native facts")
        names = ("background_bytes", "resolver_background_bytes",
                 "worker_background_bytes", "background_binding_bytes")
        background_declared = tuple(hasattr(descriptor, name) for name in names)
        if any(background_declared) and not all(background_declared):
            raise ValueError("source descriptor must declare all four Background resources or none")
        terms = ({name: getattr(descriptor, name) for name in names}
                 if all(background_declared) else {name: 0 for name in names})
        if any(type(value) is not int or value < 0 for value in terms.values()): raise ValueError("source Background resource declarations must be exact nonnegative integers")
        requirements = requirements_from(descriptor, plan, **terms,
            source_auxiliary_bytes=getattr(descriptor, 'source_auxiliary_bytes', 0))
        prior = self._policy
        # A cadence-only SessionPolicy(allocation=None) is NOT explicit.
        explicit = None if prior is None else prior.allocation
        policy = resolve_session_policy(
            requirements, envelope_bytes=envelope_bytes,
            requested_workers=declared,
            requests=(None if inflight_max is None
                      else {"reduction_inflight": int(inflight_max)}),
            flush=None if prior is None else prior.flush, allocation=explicit)
        alloc = policy.allocation
        if caller_pool and declared != alloc.workers:
            raise ValueError(f"caller pool declares {declared} workers but the "
                             f"allocation grants {alloc.workers} exactly")
        if explicit is not None:
            if declared is not None and not caller_pool and declared < alloc.workers:
                raise ValueError(f"owned worker request {declared} is below the "
                                 f"explicit grant {alloc.workers}")
            if inflight_max is not None and int(inflight_max) != alloc.reduction_inflight:
                raise ValueError(f"inflight_max {int(inflight_max)} != explicit "
                                 f"grant {alloc.reduction_inflight}")
        if prior is not None and prior.angular_support is not None:  # the Run's frozen support policy survives
            from dataclasses import replace as _replace
            policy = _replace(policy, angular_support=prior.angular_support)
        self._policy = policy
        bind(alloc)
        return alloc
    def bind_session_policy(self, policy: SessionPolicy) -> None:
        """Associate the ONE run policy the image/source owner already resolved;
        a second, different policy object is rejected."""
        if self._policy is not None and self._policy is not policy:
            raise ValueError("a different session policy is already bound")
        self._policy = policy
    @property
    def policy(self) -> SessionPolicy | None:
        """The run's one immutable policy, or ``None`` when cadence-only."""
        return self._policy

    @property
    def record_store(self) -> FrameRecordStore | None:
        return self._record_store

    @property
    def reduction_plan(self):
        """The plan this session reduces with (GI-CORRECTIONS-1222: a continuing Live output keeps its binding)."""
        session = getattr(self, "_session", None)
        return None if session is None else session.plan

    @property
    def accounting(self) -> StageLedger:
        """The composed stage-accounting authority (H10-C1).  Flush-boundary
        owners deliver persisted/durable :class:`StageReceipt`\\ s here."""
        return self._accounting

    def accounting_snapshot(self) -> StageSnapshot:
        """The public typed accounting snapshot (§4.1 exposure contract)."""
        return self._accounting.snapshot()

    def _dynamic_xye_epoch_pending(self) -> bool:
        xye = self._dynamic_transactional_xye_sink
        return bool(
            xye is not None
            and not self._dynamic_epoch_notified
            and (
                self._dynamic_epoch_drained
                or self._dynamic_epoch_anchor is not None
                or self._dynamic_epoch_seal is not None
                or self._dynamic_epoch_nexus_promoted
                or self._dynamic_epoch_xye_handoff is not None
                or xye._transition_kind == "epoch"
            )
        )

    # -- commands in -------------------------------------------------------
    def start(self) -> None:
        """Idempotent: the writer is armed at construction; emit the initial
        running state once."""
        self._emit_state()

    def submit(
        self,
        frame: Frame,
        image: np.ndarray | None = None,
        *,
        attempt_token: object = _ATTEMPT_MISSING,
    ) -> bool:
        """Feed one frame.

        Returns True when accepted, False when DROPPED (cancelled / writer-dead
        while waiting on a full in-flight window).  CALLER-CONTRACT VIOLATIONS
        RAISE rather than return False (mirroring ``ReductionSession.submit``):
        calling submit() after :meth:`finish`, or while paused, raises
        ``RuntimeError`` — these are misuse, kept loud on purpose, not a normal
        "dropped" outcome.  An accounting-authority exception also RAISES loudly.
        Before publishing an acceptance proof, the engine rejects the ticket,
        undoes its staged facts, and leaves no ledger fact, scan inventory, queue,
        reduction, sink, outcome, or completion.  Once the authority publishes the attempt,
        acceptance is irreversible even if it then raises: the item remains
        inventoried and ledger-visible, the session sticky-fails and cancels, and the
        accepted writer path completes it.  Advances submitted-progress only
        when accepted; a call that does not return (an
        operator interrupt in the engine's acceptance tail) emits no submit-side
        event, and the totals it already advanced surface on the next one.

        Acceptance itself is recorded by :meth:`_on_accepted`, which the engine
        invokes from inside its own ``submit`` at the exact point acceptance
        becomes irreversible — never here, after the writer may already have
        completed the frame.

        Called from one orchestrating thread, as are :meth:`pause`/
        :meth:`resume`.  A streaming ``executor`` must be asynchronous (its
        ``submit()`` returns before the submitted callable needs its admission
        decision); its Future need expose only a blocking ``result()``."""
        dynamic = self._dynamic_accounting
        if dynamic is None:
            if attempt_token is not _ATTEMPT_MISSING:
                raise ValueError("static ScanSession rejects an attempt_token")
        else:
            xye = self._dynamic_transactional_xye_sink
            if xye is not None and (
                xye._settlement_pending or self._dynamic_xye_epoch_pending()
            ):
                raise RuntimeError("dynamic submit has pending XYE settlement")
            if (
                self._dynamic_epoch_notified
                and not self._dynamic_xye_only_continuation
            ):
                raise RuntimeError(
                    "dynamic submit requires an advancing live intent after commit")
            if attempt_token is _ATTEMPT_MISSING:
                raise TypeError("dynamic ScanSession submit is missing attempt_token")
            dynamic.validate_submission(attempt_token, int(frame.index))
            if self._dynamic_submit_token is not None:
                raise RuntimeError("dynamic submit capability is already in use")
            self._dynamic_submit_token = attempt_token
        try:
            accepted = self._session.submit(frame, image)
        finally:
            if dynamic is not None:
                self._dynamic_submit_token = None
        if accepted:
            self._emit_progress()
        else:
            if dynamic is None:
                self._accounting.record_refused(int(frame.index))
        return accepted

    def pause(self, timeout: float | None = None) -> bool:
        """Quiesce the writer at a frame boundary (delegates to
        ``ReductionSession.pause``).  Returns whether it fully drained."""
        drained = self._session.pause(timeout=timeout)
        self._emit_state()
        return drained

    def resume(self) -> None:
        self._session.resume()
        self._emit_state()

    def stop(self) -> None:
        """Cooperative cancel (sets the cancel token); the writer stops at the
        next boundary.  Call :meth:`finish` to drain + finalize."""
        xye = getattr(self, "_dynamic_transactional_xye_sink", None)
        if xye is not None and (
            xye._settlement_pending or self._dynamic_xye_epoch_pending()
        ):
            raise RuntimeError("dynamic stop has pending XYE settlement")
        if self._dynamic_accounting is not None and not self._dynamic_stop_requested:
            self._dynamic_accounting.stop()
            self._dynamic_stop_requested = True
        if xye is not None and not self._session.drain():
            raise RuntimeError("dynamic Stop could not drain its accepted prefix")
        _request_cancel(self._session.cancel_token)
        self._emit_state()

    def finish(self, *, raise_on_failure: bool = True,
               join_timeout: float | None = None) -> ReductionResult:
        """Drain the writer, finalize the sink, return the result.  Idempotent:
        a second finish() returns the same result and does NOT re-emit a
        state-change event (so a bridge that tears down on the running→finished
        transition can't double-fire)."""
        if self._dynamic_accounting is None:
            was_running = self.is_running
            try:
                result = self._session.finish(
                    raise_on_failure=raise_on_failure, join_timeout=join_timeout)
            finally:
                self._final_sweep()
            if was_running:
                self._emit_state()
            return result
        return self._finish_dynamic(
            raise_on_failure=raise_on_failure, join_timeout=join_timeout,
        )

    @property
    def terminal_result(self) -> NexusTerminalResult | None:
        return self._terminal_result

    def _freeze_dynamic_result(
        self, join_timeout: float | None,
    ) -> ReductionResult:
        if self._dynamic_frozen_result is None:
            self._dynamic_frozen_result = self._session.finish(
                raise_on_failure=False, join_timeout=join_timeout,
            )
            self._dynamic_primary_error = self._session._current_failure()
        return self._dynamic_frozen_result

    def _dynamic_integrity_hold(self) -> BaseException | None:
        """Settle a held dynamic output as failed unless its exact unresolved close can restore execution.

        Active and terminal checkpoint/terminal-seal retries require EXECUTING and cannot leave a hold themselves.
        A retained controlled close can still finish its proof and restore EXECUTING; preserve that retry instead.
        """
        sink = self._dynamic_nexus_sink
        transaction = None if sink is None else getattr(sink, "_transaction", None)
        if transaction is None:
            return None
        phase = getattr(transaction.snapshot(), "phase", None)
        if getattr(phase, "value", phase) != "integrity-hold":
            return None
        if sink.integrity_hold_retryable:
            return None
        return self._dynamic_primary_error or RuntimeError("the output transaction is in integrity-hold")

    def _mark_dynamic_failure(self, error: BaseException) -> ReductionResult:
        if self._dynamic_primary_error is None:
            self._dynamic_primary_error = error
        result = self._dynamic_frozen_result
        if result is None:
            raise RuntimeError("dynamic terminal result was not frozen")
        if not result.failed:
            result = replace(result, failed=True, error=str(error))
            self._dynamic_frozen_result = result
        return result

    def _settle_dynamic_graph(self, result, *, failed):
        if self._dynamic_graph_terminal_settled:
            return self._terminal_result
        sink = self._user_sink
        if sink is None:
            value = None
        elif failed:
            abort = getattr(sink, "abort", None)
            value = (abort if callable(abort) else sink.finish)(result)
        else:
            value = sink.finish(result)
        if self._dynamic_nexus_sink is not None:
            if type(value) is not NexusTerminalResult:
                raise RuntimeError("dynamic Nexus graph returned no typed terminal")
            self._terminal_result = value
        elif value is not None:
            raise RuntimeError("dynamic Memory graph returned Nexus terminal truth")
        self._dynamic_graph_terminal_settled = True
        return self._terminal_result

    def _require_external_publication_sink(self):
        nexus = self._dynamic_nexus_sink
        if (
            self._dynamic_accounting is None
            or nexus is None
            or self._user_sink is not nexus
            or nexus._finite_candidate is None
            or self._dynamic_transactional_xye_sink is not None
            or self._dynamic_nexus_checkpoint_threshold is not None
            or self._dynamic_epoch_seal is not None
            or self._dynamic_epoch_notified
        ):
            raise RuntimeError(
                "external publication requires one exact finite-candidate Nexus run"
            )
        return nexus

    def _require_external_publication_seal(
        self, seal: ExternalPublicationSeal,
    ) -> None:
        if (
            type(seal) is not ExternalPublicationSeal
            or seal._session is not self
            or seal is not self._dynamic_external_publication_seal
            or not self._dynamic_external_publication_pending
            or self._dynamic_finish_seal is None
        ):
            raise RuntimeError("external publication requires its exact active seal")

    def _settle_external_publication_boundary(
        self,
        kind: str,
        action: Callable[[], None],
        terminal_state: DynamicRunState,
    ) -> None:
        prior = self._dynamic_external_publication_transition
        if prior is not None and prior != kind:
            raise RuntimeError(
                "external publication terminal transition cannot change kind"
            )
        if (
            prior == kind
            and self._dynamic_boundary.terminal_boundary_complete(terminal_state)
        ):
            self._dynamic_external_publication_boundary_settled = True
            return
        self._dynamic_external_publication_transition = kind
        if self._dynamic_external_publication_boundary_settled:
            return
        try:
            action()
        except BaseException:
            # A wrapper may raise after the accounting boundary completed and
            # dropped its owners.  Observe terminal truth before allowing an
            # exact same-kind retry; never attempt the opposite transition.
            if self._dynamic_boundary.terminal_boundary_complete(terminal_state):
                self._dynamic_external_publication_boundary_settled = True
            raise
        else:
            self._dynamic_external_publication_boundary_settled = True

    def _abort_external_publication_preparation(
        self,
        nexus,
        error: BaseException,
    ) -> None:
        prior = self._dynamic_external_publication_error
        if prior is None:
            self._dynamic_external_publication_error = error
        elif prior is not error:
            raise RuntimeError(
                "external publication preparation retry changed its failure"
            )
        primary = self._dynamic_external_publication_error
        cleanup: BaseException | None = None
        if not self._dynamic_external_candidate_aborted:
            try:
                nexus._abort_external_publication()
            except BaseException as failure:
                cleanup = failure
            else:
                self._dynamic_external_candidate_aborted = True
                self._dynamic_graph_terminal_settled = True
        if cleanup is None:
            try:
                self._settle_external_publication_boundary(
                    "ABORT",
                    lambda: self._dynamic_boundary.epoch_aborted(
                        self, self._dynamic_owner_token, str(primary),
                    ),
                    DynamicRunState.ABORTED,
                )
            except BaseException as failure:
                try:
                    recovery_error = (
                        self._dynamic_boundary.recover_external_terminal(
                            self,
                            self._dynamic_owner_token,
                            self._dynamic_finish_seal,
                            DynamicRunState.ABORTED,
                            primary,
                        )
                    )
                except BaseException as recovery_failure:
                    cleanup = recovery_failure
                    try:
                        cleanup.add_note(str(failure)[:1024])
                    except BaseException:
                        pass
                else:
                    self._dynamic_external_publication_transition = "ABORT"
                    self._dynamic_external_publication_boundary_settled = True
                    if recovery_error is not None:
                        try:
                            primary.add_note(str(recovery_error)[:1024])
                        except BaseException:
                            pass
        if cleanup is None:
            try:
                self._finalize_external_publication()
            except BaseException as failure:
                cleanup = failure
        if cleanup is not None:
            raise primary from cleanup
        raise primary

    def _finalize_external_publication(self) -> None:
        # Immutable publication truth is already fixed by the accounting
        # boundary.  Latch it before best-effort UI/store teardown so a stale
        # projection or observer cannot replace COMMIT/ABORT/HOLD.
        self._dynamic_terminal_settled = True
        self._dynamic_external_publication_pending = False
        first: BaseException | None = None
        try:
            if self._record_store is not None:
                with self._projection_lock:
                    self._reconcile_locked(self._record_store.labels())
                    self._record_store.clear_checkpoint_recoverable()
        except BaseException as error:
            first = error
        try:
            self._final_sweep()
        except BaseException as error:
            first = error if first is None else first
            if first is not error:
                try:
                    first.add_note(str(error)[:1024])
                except BaseException:
                    pass
        try:
            if not self._terminal_state_emitted:
                self._terminal_state_emitted = True
                self._emit_state()
        except BaseException as error:
            first = error if first is None else first
            if first is not error:
                try:
                    first.add_note(str(error)[:1024])
                except BaseException:
                    pass
        if first is not None:
            raise first

    def prepare_external_publication(
        self, *, join_timeout: float | None = None,
    ) -> ExternalPublicationSeal:
        """Close one private finite candidate without promoting its receipts."""

        nexus = self._require_external_publication_sink()
        if self._dynamic_external_publication_pending:
            return self._dynamic_external_publication_seal
        if (
            self._dynamic_external_publication_error is not None
            and self._dynamic_external_publication_transition != "HOLD"
            and not self._dynamic_terminal_settled
        ):
            self._abort_external_publication_preparation(
                nexus, self._dynamic_external_publication_error,
            )
        if self._dynamic_terminal_settled:
            raise RuntimeError("external publication is already terminal")
        result = self._freeze_dynamic_result(join_timeout)
        if not self._session.sink_terminal_safe:
            raise self._dynamic_primary_error or RuntimeError(
                "dynamic writer remains able to call the finite candidate"
            )
        stopped = bool(
            self._dynamic_stop_requested
            or result.cancelled
            or _cancel_requested(self._session.cancel_token)
        )
        if result.failed or stopped:
            error = self._dynamic_primary_error or RuntimeError(
                "finite candidate stopped before external publication"
            )
            self._abort_external_publication_preparation(nexus, error)
        try:
            self._event_sink.flush(force=True)
            outcome = nexus._prepare_external_publication(result)
            if (
                outcome.target != nexus.path
                or outcome.partial_path is not None
                or outcome.stream_terminal is not None
            ):
                raise RuntimeError(
                    "finite candidate preparation returned public terminal truth"
                )
            self._dynamic_graph_terminal_settled = True
            self._dynamic_finish_seal = (
                self._dynamic_boundary.prepare_session_finish(
                    self, self._dynamic_owner_token, stopped=False,
                )
            )
        except BaseException as error:
            self._abort_external_publication_preparation(nexus, error)
        seal = ExternalPublicationSeal(self, _EXTERNAL_PUBLICATION_CLAIM)
        self._dynamic_external_publication_seal = seal
        self._dynamic_external_publication_pending = True
        return seal

    def _commit_external_publication_locked(
        self,
        seal: ExternalPublicationSeal,
        publication: FiniteArtifactResult,
    ) -> None:
        nexus = self._require_external_publication_sink()
        self._require_external_publication_seal(seal)
        request = nexus._finite_candidate[1]
        if (
            type(publication) is not FiniteArtifactResult
            or publication.request is not request
            or publication.disposition not in {
                FiniteArtifactDisposition.COMMITTED,
                FiniteArtifactDisposition.ALREADY_COMMITTED,
            }
            or publication.terminal is None
            or publication.commit_identity is None
        ):
            raise TypeError("external publication commit truth is not exact")
        prior = self._dynamic_external_publication_result
        if prior is not None and publication is not prior:
            raise RuntimeError("external publication retry changed its result")
        if self._dynamic_external_publication_error is not None:
            raise RuntimeError(
                "external publication commit conflicts with a prior failure"
            )
        self._dynamic_external_publication_result = publication
        self._settle_external_publication_boundary(
            "COMMIT",
            lambda: self._dynamic_boundary.session_finished(
                self,
                self._dynamic_owner_token,
                self._dynamic_finish_seal,
                publication.commit_identity,
            ),
            DynamicRunState.FINISHED,
        )
        self._finalize_external_publication()

    def commit_external_publication(
        self,
        seal: ExternalPublicationSeal,
        publication: FiniteArtifactResult,
    ) -> None:
        """Promote staged receipts after exact immutable publication succeeds."""

        with self._dynamic_external_publication_lock:
            self._commit_external_publication_locked(seal, publication)

    def _hold_external_publication_locked(
        self,
        seal: ExternalPublicationSeal,
        error: FiniteArtifactPublicationHeld,
    ) -> None:
        nexus = self._require_external_publication_sink()
        self._require_external_publication_seal(seal)
        if (
            type(error) is not FiniteArtifactPublicationHeld
            or error.request is not nexus._finite_candidate[1]
        ):
            raise TypeError("external publication hold is not exact")
        prior = self._dynamic_external_publication_error
        if prior is not None and error is not prior:
            raise RuntimeError("external publication hold changed its failure")
        if self._dynamic_external_publication_result is not None:
            raise RuntimeError("committed external publication cannot become held")
        self._dynamic_external_publication_error = error
        self._settle_external_publication_boundary(
            "HOLD",
            lambda: self._dynamic_boundary.publication_held(
                self,
                self._dynamic_owner_token,
                str(error),
            ),
            DynamicRunState.HELD,
        )
        self._finalize_external_publication()

    def hold_external_publication(
        self,
        seal: ExternalPublicationSeal,
        error: FiniteArtifactPublicationHeld,
    ) -> None:
        """Retain the finish seal when a visible link lacks terminal proof."""

        with self._dynamic_external_publication_lock:
            self._hold_external_publication_locked(seal, error)

    def _abort_external_publication_locked(
        self,
        seal: ExternalPublicationSeal,
        outcome: FiniteArtifactResult | BaseException,
    ) -> None:
        nexus = self._require_external_publication_sink()
        self._require_external_publication_seal(seal)
        if (
            type(outcome) is FiniteArtifactPublicationHeld
            or type(self._dynamic_external_publication_error)
            is FiniteArtifactPublicationHeld
            or self._dynamic_external_publication_result is not None
        ):
            raise RuntimeError("a visible publication cannot be aborted")
        if type(outcome) is FiniteArtifactResult:
            if (
                outcome.request is not nexus._finite_candidate[1]
                or outcome.disposition is not FiniteArtifactDisposition.ABORTED
                or outcome.terminal is not None
            ):
                raise TypeError("external publication abort truth is not exact")
        elif not isinstance(outcome, BaseException):
            raise TypeError("external publication abort requires a result or error")
        prior = self._dynamic_external_publication_error
        if prior is not None and outcome is not prior:
            raise RuntimeError("external publication retry changed its abort")
        self._dynamic_external_publication_error = outcome
        self._settle_external_publication_boundary(
            "ABORT",
            lambda: self._dynamic_boundary.epoch_aborted(
                self, self._dynamic_owner_token, str(outcome),
            ),
            DynamicRunState.ABORTED,
        )
        self._finalize_external_publication()

    def abort_external_publication(
        self,
        seal: ExternalPublicationSeal,
        outcome: FiniteArtifactResult | BaseException,
    ) -> None:
        """Discard staged receipts after a proven pre-link failure or abort."""

        with self._dynamic_external_publication_lock:
            self._abort_external_publication_locked(seal, outcome)

    def _recover_external_publication_settlement(
        self,
        seal: ExternalPublicationSeal,
        outcome: FiniteArtifactResult | BaseException,
    ) -> None:
        """Retry the exact latched transition below an interrupted public wrapper."""

        with self._dynamic_external_publication_lock:
            try:
                if type(outcome) is FiniteArtifactPublicationHeld:
                    self._hold_external_publication_locked(seal, outcome)
                elif (
                    type(outcome) is FiniteArtifactResult
                    and outcome.disposition in {
                        FiniteArtifactDisposition.COMMITTED,
                        FiniteArtifactDisposition.ALREADY_COMMITTED,
                    }
                ):
                    self._commit_external_publication_locked(seal, outcome)
                else:
                    self._abort_external_publication_locked(seal, outcome)
            except BaseException as primary:
                if self._dynamic_terminal_settled:
                    raise
                if type(outcome) is FiniteArtifactPublicationHeld:
                    kind = "HOLD"
                    state = DynamicRunState.HELD
                    value = outcome
                elif (
                    type(outcome) is FiniteArtifactResult
                    and outcome.disposition in {
                        FiniteArtifactDisposition.COMMITTED,
                        FiniteArtifactDisposition.ALREADY_COMMITTED,
                    }
                ):
                    kind = "COMMIT"
                    state = DynamicRunState.FINISHED
                    value = outcome.commit_identity
                else:
                    kind = "ABORT"
                    state = DynamicRunState.ABORTED
                    value = outcome
                recovery_error = self._dynamic_boundary.recover_external_terminal(
                    self,
                    self._dynamic_owner_token,
                    self._dynamic_finish_seal,
                    state,
                    value,
                )
                self._dynamic_external_publication_transition = kind
                self._dynamic_external_publication_boundary_settled = True
                try:
                    self._finalize_external_publication()
                except BaseException as finalization_error:
                    if recovery_error is not None:
                        try:
                            finalization_error.add_note(
                                str(recovery_error)[:1024]
                            )
                        except BaseException:
                            pass
                    raise
                if recovery_error is not None:
                    try:
                        primary.add_note(str(recovery_error)[:1024])
                    except BaseException:
                        pass
                raise primary

    def _finish_dynamic(
        self, *, raise_on_failure: bool, join_timeout: float | None,
    ) -> ReductionResult:
        if (
            self._dynamic_nexus_sink is not None
            and self._dynamic_nexus_sink._finite_candidate is not None
            and not self._dynamic_terminal_settled
        ):
            raise RuntimeError(
                "finite candidate requires prepare_external_publication()"
            )
        if self._dynamic_transactional_xye_sink is not None:
            return self._finish_dynamic_xye(
                raise_on_failure=raise_on_failure,
                join_timeout=join_timeout,
            )
        result = self._freeze_dynamic_result(join_timeout)
        if not self._session.sink_terminal_safe:
            raise self._dynamic_primary_error or RuntimeError(
                "dynamic writer remains able to call the sink"
            )
        if self._dynamic_terminal_settled:
            if raise_on_failure and result.failed:
                error = self._dynamic_primary_error
                if error is not None:
                    raise error
            return result
        boundary = self._dynamic_boundary
        owner = self._dynamic_owner_token
        failed = bool(result.failed)
        held = None if failed else self._dynamic_integrity_hold()
        if held is not None:
            result, failed = self._mark_dynamic_failure(held), True
        stopped = bool(self._dynamic_stop_requested or result.cancelled or _cancel_requested(self._session.cancel_token) and (self._dynamic_nexus_sink is None or self._dynamic_nexus_sink._transaction is None or not self._dynamic_nexus_sink._transaction.snapshot().writer_succeeded))
        if stopped and not result.cancelled: result = replace(result, cancelled=True); self._dynamic_frozen_result = result

        if not failed and self._dynamic_finish_seal is None:
            try:
                if not (
                    self._dynamic_nexus_sink is not None
                    and self._dynamic_nexus_sink.finalization_started
                ):
                    try:
                        self._event_sink.flush(force=True)
                    except BaseException as error:
                        self._dynamic_flush_error = error
                        raise
                if _cancel_requested(self._session.cancel_token) and (self._dynamic_nexus_sink is None or self._dynamic_nexus_sink._transaction is None or not self._dynamic_nexus_sink._transaction.snapshot().writer_succeeded): stopped = True; result = replace(result, cancelled=True); self._dynamic_frozen_result = result
                # Completed arithmetic can still await the writer's terminal
                # readback and receipts. Reject unfinished attempts here, but
                # seal FINISHED only after settling the sink (as with XYE).
                if not stopped and self._dynamic_has_unresolved_attempt():
                    raise RuntimeError(
                        "session finish cannot abandon unresolved dynamic work"
                    )
            except BaseException as error:
                result = self._mark_dynamic_failure(error)
                failed = True

        if not failed and not stopped and _cancel_requested(self._session.cancel_token) and (self._dynamic_nexus_sink is None or self._dynamic_nexus_sink._transaction is None or not self._dynamic_nexus_sink._transaction.snapshot().writer_succeeded): result = self._mark_dynamic_failure(RuntimeError("dynamic settlement cancelled before commit")); failed = True
        if failed:
            value = self._settle_dynamic_graph(result, failed=True)
            if value is not None and value.disposition is NexusTerminalDisposition.COMMITTED:
                self._promote_dynamic_terminal_nexus(value)
                if self._dynamic_finish_seal is None:
                    self._dynamic_finish_seal = boundary.prepare_session_finish(
                        self, owner, stopped=stopped,
                    )
                boundary.session_finished(
                    self, owner, self._dynamic_finish_seal, value.commit_identity,
                )
            else:
                if value is not None and value.disposition is not NexusTerminalDisposition.ABORTED:
                    raise RuntimeError("dynamic abort returned contradictory terminal truth")
                boundary.epoch_aborted(
                    self, owner,
                    str(self._dynamic_primary_error or "dynamic run aborted"),
                )
            self._dynamic_terminal_settled = True
        else:
            value = self._settle_dynamic_graph(result, failed=False)
            self._promote_dynamic_terminal_nexus(value)
            if (
                self._dynamic_finish_seal is None
                and (
                    value is None
                    or value.disposition is NexusTerminalDisposition.COMMITTED
                    or stopped
                )
            ):
                self._dynamic_finish_seal = boundary.prepare_session_finish(
                    self, owner, stopped=stopped,
                )
            if value is None:
                if stopped:
                    boundary.session_stopped(
                        self, owner, self._dynamic_finish_seal,
                        "dynamic session stopped without a Nexus transaction",
                    )
                else:
                    boundary.session_finished(
                        self, owner, self._dynamic_finish_seal, owner,
                    )
            elif value.disposition is NexusTerminalDisposition.COMMITTED:
                boundary.session_finished(
                    self, owner, self._dynamic_finish_seal, value.commit_identity,
                )
            elif stopped and value.disposition is NexusTerminalDisposition.ABORTED:
                boundary.session_stopped(
                    self, owner, self._dynamic_finish_seal,
                    "dynamic session stopped before a canonical prefix",
                )
            else:
                error = RuntimeError("dynamic finish resolved to ABORTED")
                self._mark_dynamic_failure(error)
                boundary.epoch_aborted(self, owner, str(error))
            self._dynamic_terminal_settled = True

        if self._record_store is not None:
            with self._projection_lock:
                self._reconcile_locked(self._record_store.labels())
                self._record_store.clear_checkpoint_recoverable()
        self._final_sweep()
        if not self._terminal_state_emitted:
            self._terminal_state_emitted = True
            self._emit_state()
        result = self._dynamic_frozen_result
        if raise_on_failure and result.failed:
            error = self._dynamic_primary_error
            if error is not None:
                raise error
        return result

    def _dynamic_has_unresolved_attempt(self) -> bool:
        snapshot = self._dynamic_accounting.snapshot()
        return any(
            snapshot.attempt_states[tokens[-1]] in {
                DynamicAttemptState.PROVISIONAL,
                DynamicAttemptState.ENQUEUED,
                DynamicAttemptState.ACCEPTED,
                DynamicAttemptState.FAILED_RETRYABLE,
            }
            for tokens in snapshot.attempts.values() if tokens
        )

    def _promote_dynamic_terminal_nexus(self, value) -> None:
        nexus = self._dynamic_nexus_sink
        if nexus is None:
            if value is not None:
                raise RuntimeError("XYE-only graph returned Nexus terminal truth")
            return
        if type(value) is not NexusTerminalResult:
            raise RuntimeError("dynamic Nexus graph returned no typed terminal")
        if value.disposition is NexusTerminalDisposition.ABORTED:
            return
        if value.disposition is not NexusTerminalDisposition.COMMITTED:
            raise RuntimeError("dynamic Nexus graph returned contradictory truth")
        if self._dynamic_terminal_nexus_promoted:
            return
        if self._dynamic_epoch_seal is None:
            self._dynamic_epoch_seal = self._dynamic_boundary.prepare_epoch_commit(
                self, self._dynamic_owner_token,
            )
        self._dynamic_boundary.epoch_committed(
            self,
            self._dynamic_owner_token,
            self._dynamic_epoch_seal,
            value.commit_identity,
        )
        self._dynamic_terminal_nexus_promoted = True
        self._dynamic_epoch_seal = None

    def _complete_dynamic_terminal(self, *, raise_on_failure: bool):
        if self._record_store is not None:
            with self._projection_lock:
                self._reconcile_locked(self._record_store.labels())
                self._record_store.clear_checkpoint_recoverable()
        self._final_sweep()
        if not self._terminal_state_emitted:
            self._terminal_state_emitted = True
            self._emit_state()
        result = self._dynamic_frozen_result
        if raise_on_failure and result.failed:
            error = self._dynamic_primary_error
            if error is not None:
                raise error
        return result

    def _finish_dynamic_xye(
        self, *, raise_on_failure: bool, join_timeout: float | None,
    ) -> ReductionResult:
        xye = self._dynamic_transactional_xye_sink
        if (
            xye._transition_kind == "epoch"
            or (
                not self._dynamic_epoch_notified
                and (
                    self._dynamic_epoch_drained
                    or self._dynamic_epoch_nexus_promoted
                    or self._dynamic_epoch_anchor is not None
                    or self._dynamic_epoch_xye_handoff is not None
                    or self._dynamic_epoch_seal is not None
                )
            )
        ):
            raise RuntimeError(
                "dynamic finish cannot replace a pending XYE epoch settlement"
            )
        result = self._freeze_dynamic_result(join_timeout)
        if not self._session.sink_terminal_safe:
            raise self._dynamic_primary_error or RuntimeError(
                "dynamic writer remains able to call the sink"
            )
        if self._dynamic_terminal_settled:
            return self._complete_dynamic_terminal(
                raise_on_failure=raise_on_failure,
            )

        boundary = self._dynamic_boundary
        owner = self._dynamic_owner_token
        stopped = bool(self._dynamic_stop_requested or result.cancelled)
        failed = bool(result.failed)
        held = None if failed else self._dynamic_integrity_hold()
        if held is not None:
            result, failed = self._mark_dynamic_failure(held), True
        if not failed and not stopped and self._dynamic_has_unresolved_attempt():
            result = self._mark_dynamic_failure(RuntimeError(
                "session finish cannot abandon unresolved dynamic work"
            ))
            failed = True

        if failed:
            value = self._settle_dynamic_graph(result, failed=True)
            self._promote_dynamic_terminal_nexus(value)
            boundary.epoch_aborted(
                self, owner,
                str(self._dynamic_primary_error or "dynamic run aborted"),
            )
            self._dynamic_terminal_settled = True
            return self._complete_dynamic_terminal(
                raise_on_failure=raise_on_failure,
            )

        # A failed terminal step retains its writer cursor. Retry finish itself
        # instead of re-entering the active-row flush after finalization began.
        if not self._dynamic_graph_terminal_settled and not (
            self._dynamic_nexus_sink is not None
            and self._dynamic_nexus_sink.finalization_started
        ):
            self._event_sink.flush(force=True)
        value = self._settle_dynamic_graph(result, failed=False)
        if (
            value is not None
            and value.disposition is NexusTerminalDisposition.ABORTED
            and not stopped
        ):
            error = RuntimeError("dynamic finish resolved to ABORTED")
            result = self._mark_dynamic_failure(error)
            xye.abort(result)
            boundary.epoch_aborted(self, owner, str(error))
            self._dynamic_terminal_settled = True
            return self._complete_dynamic_terminal(
                raise_on_failure=raise_on_failure,
            )
        self._promote_dynamic_terminal_nexus(value)

        if self._dynamic_finish_seal is None:
            handoff = xye._settle_transition("finish", boundary)
            if (
                self._dynamic_finish_xye_handoff is not None
                and self._dynamic_finish_xye_handoff is not handoff
            ):
                raise RuntimeError("dynamic XYE finish identity changed")
            self._dynamic_finish_xye_handoff = handoff
            canonical = (
                value is not None
                and value.disposition is NexusTerminalDisposition.COMMITTED
            ) or xye._has_canonical_output
            self._dynamic_finish_callback_kind = (
                "stopped" if stopped and not canonical else "finished"
            )
            self._dynamic_finish_seal = boundary.prepare_session_finish(
                self, owner, stopped=stopped,
            )

        handoff = self._dynamic_finish_xye_handoff
        if self._dynamic_finish_callback_kind == "stopped":
            boundary.session_stopped(
                self,
                owner,
                self._dynamic_finish_seal,
                "dynamic session stopped before a canonical prefix",
            )
        elif self._dynamic_finish_callback_kind == "finished":
            boundary.session_finished(
                self, owner, self._dynamic_finish_seal, handoff,
            )
        else:
            raise RuntimeError("dynamic XYE finish lost its terminal callback")
        xye._acknowledge_transition(handoff)
        self._dynamic_terminal_settled = True
        return self._complete_dynamic_terminal(raise_on_failure=raise_on_failure)

    def commit_epoch(self):
        """Commit one dynamic H23 epoch while retaining this exact session."""
        if self._dynamic_transactional_xye_sink is not None:
            return self._commit_dynamic_xye_epoch()
        if self._dynamic_accounting is None or self._dynamic_nexus_sink is None:
            raise RuntimeError("commit_epoch requires one dynamic Nexus owner")
        if self._dynamic_nexus_sink._finite_candidate is not None:
            raise RuntimeError("finite candidate does not support epoch commit")
        if self._dynamic_frozen_result is not None or self._dynamic_stop_requested:
            raise RuntimeError("terminal dynamic session cannot commit another epoch")
        if self._dynamic_epoch_notified:
            return self._dynamic_settled_epoch_anchor
        if self._dynamic_epoch_seal is None:
            if not self._session.drain():
                raise RuntimeError("dynamic epoch writer did not drain")
            failure = self._session._current_failure()
            if failure is not None:
                raise failure
            self._event_sink.flush(force=True)
            self._dynamic_epoch_seal = self._dynamic_boundary.prepare_epoch_commit(
                self, self._dynamic_owner_token,
            )
        if self._dynamic_epoch_anchor is None:
            current = ReductionResult(
                self.scan.name, {}, self._session._completed,
            )
            self._dynamic_epoch_anchor = self._dynamic_nexus_sink.commit_epoch(current)
        anchor = self._dynamic_epoch_anchor
        self._dynamic_boundary.epoch_committed(
            self, self._dynamic_owner_token, self._dynamic_epoch_seal, anchor,
        )
        self._dynamic_settled_epoch_anchor = anchor
        self._dynamic_epoch_seal = None
        self._dynamic_epoch_anchor = None
        self._dynamic_epoch_notified = True
        if self._record_store is not None:
            with self._projection_lock:
                self._reconcile_locked(self._record_store.labels())
                self._record_store.clear_checkpoint_recoverable()
        return anchor

    def _commit_dynamic_xye_epoch(self):
        if self._dynamic_accounting is None:
            raise RuntimeError("commit_epoch requires dynamic accounting")
        if self._dynamic_frozen_result is not None or self._dynamic_stop_requested:
            raise RuntimeError("terminal dynamic session cannot commit another epoch")
        xye = self._dynamic_transactional_xye_sink
        if xye._transition_kind == "finish":
            raise RuntimeError("an XYE terminal transition remains unsettled")
        if self._dynamic_epoch_notified:
            return self._dynamic_settled_epoch_anchor
        if not self._dynamic_epoch_drained:
            if not self._session.drain():
                raise RuntimeError("dynamic epoch writer did not drain")
            failure = self._session._current_failure()
            if failure is not None:
                raise failure
            self._event_sink.flush(force=True)
            self._dynamic_epoch_drained = True

        nexus = self._dynamic_nexus_sink
        if nexus is not None and not self._dynamic_epoch_nexus_promoted:
            if self._dynamic_epoch_anchor is None:
                current = ReductionResult(
                    self.scan.name, {}, self._session._completed,
                )
                self._dynamic_epoch_anchor = nexus.commit_epoch(current)
            if self._dynamic_epoch_seal is None:
                self._dynamic_epoch_seal = (
                    self._dynamic_boundary.prepare_epoch_commit(
                        self, self._dynamic_owner_token,
                    )
                )
            self._dynamic_boundary.epoch_committed(
                self,
                self._dynamic_owner_token,
                self._dynamic_epoch_seal,
                self._dynamic_epoch_anchor,
            )
            self._dynamic_epoch_nexus_promoted = True
            self._dynamic_epoch_seal = None

        if self._dynamic_epoch_xye_handoff is None:
            self._dynamic_epoch_xye_handoff = xye._settle_transition(
                "epoch", self._dynamic_boundary,
            )
        handoff = self._dynamic_epoch_xye_handoff
        if self._dynamic_epoch_seal is None:
            self._dynamic_epoch_seal = self._dynamic_boundary.prepare_epoch_commit(
                self, self._dynamic_owner_token,
            )
        self._dynamic_boundary.epoch_committed(
            self,
            self._dynamic_owner_token,
            self._dynamic_epoch_seal,
            handoff,
        )
        xye._acknowledge_transition(handoff)
        settled = self._dynamic_epoch_anchor if nexus is not None else handoff
        self._dynamic_settled_epoch_anchor = settled
        self._dynamic_epoch_seal = None
        self._dynamic_epoch_anchor = None
        self._dynamic_epoch_xye_handoff = None
        self._dynamic_epoch_nexus_promoted = False
        self._dynamic_epoch_drained = False
        self._dynamic_epoch_notified = True
        if self._record_store is not None:
            with self._projection_lock:
                self._reconcile_locked(self._record_store.labels())
                self._record_store.clear_checkpoint_recoverable()
        return settled

    def extend_live(self, intent: AppendIntent) -> AppendDecision:
        """Continue this exact same-run output lineage."""
        if type(intent) is not AppendIntent:
            raise TypeError("extend_live requires an exact AppendIntent")
        xye = self._dynamic_transactional_xye_sink
        if xye is not None and (
            xye._settlement_pending or self._dynamic_xye_epoch_pending()
        ):
            raise RuntimeError("same-run continuation has pending XYE settlement")
        extend_live = self._dynamic_extend_live
        owner = self._dynamic_extension_owner
        current_intent = self._dynamic_current_intent
        if extend_live is None or owner is None or current_intent is None:
            raise RuntimeError(
                "session has no captured same-run continuation capability"
            )
        if (
            self._dynamic_epoch_seal is not None
            or self._dynamic_finish_seal is not None
            or self._dynamic_frozen_result is not None
            or self._dynamic_terminal_settled
            or self._dynamic_primary_error is not None
        ):
            raise RuntimeError("same-run continuation has pending terminal work")
        if self._dynamic_submit_token is not None:
            raise RuntimeError("same-run continuation cannot overlap submission")
        if (
            self._dynamic_stop_requested
            or _cancel_requested(self._session.cancel_token)
            or self._session.is_paused
            or not self._session.is_running
        ):
            raise RuntimeError("same-run continuation requires an active session")
        if self._session._current_failure() is not None:
            raise RuntimeError("same-run continuation refuses a failed session")
        if not self._session.drain(timeout=0.0):
            raise RuntimeError("same-run continuation requires a drained writer")
        self._dynamic_accounting.writer_boundary.require_clean_live_continuation(
            self, self._dynamic_owner_token,
        )
        replay = intent == current_intent
        decision = extend_live(owner, intent)
        if not replay:
            self._dynamic_current_intent = intent
            self._dynamic_epoch_notified = False
        return decision

    def _final_sweep(self) -> None:
        store = self._record_store
        with self._projection_lock:
            if self._swept:
                return
            self._swept = True
            if store is None:
                return
            for label in store.labels():
                try:
                    if self._fenced_locked(int(label)):
                        continue        # a blocked pair keeps its heavy data
                    store.release_heavy(label)
                except Exception:
                    logger.exception(
                        "ScanSession final sweep failed for label %r", label)
    def flush(self, *, force: bool = False) -> None:
        """Contract pass-through to the sink's optional ``flush`` hook (ADR-0004
        §4).  No-op for a sink without one.  A forced flush writes and seals
        every settled dynamic NeXus record, so it also restarts the
        ``semantic_checkpoint_frame_cap`` cadence that
        :meth:`_on_dynamic_nexus_batch_settled` counts from the last seal."""
        self._event_sink.flush(force=force)
        if force and self._dynamic_nexus_sink is not None:
            self._dynamic_nexus_checkpoint_count = 0

    def set_generation(self, generation: int) -> None:
        """Set the stale-render stamp put on subsequent events (ADR-0004 §2).
        Caller-owned; the session never auto-advances it (esp. not on
        pause/resume)."""
        with self._lock:
            self._generation = int(generation)

    # -- state out ---------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._session.is_running

    @property
    def primary_error(self) -> BaseException | None:
        """The first failure of this dynamic session (its terminal result carries it only as text), or None. Before the
        session finishes, the first failure its reduction recorded (a frame's read or write); finishing freezes it."""
        return self._dynamic_primary_error or self._session._current_failure()

    def is_output_write_failure(self, error: BaseException) -> bool:
        """Whether the recorded failure came from writing or flushing the sink."""
        return error is not None and (
            error is self._dynamic_flush_error or self._session._is_sink_write_failure(error)
        )

    @property
    def is_paused(self) -> bool:
        return self._session.is_paused

    @property
    def frames_submitted(self) -> int:
        """DERIVED (§4.1): the number of DISTINCT accepted label identities.
        A re-feed of a known label cannot increase it."""
        return self._accounting.accepted_label_count()

    @property
    def frames_completed(self) -> int:
        """DERIVED (§4.1): the number of DISTINCT labels whose top-level sink
        hook returned successfully at least once during the run.  Monotonic —
        a later replacement whose write fails cannot decrement it — and a
        re-feed cannot inflate it."""
        return self._accounting.written_label_count()

    @property
    def scan(self):
        """The underlying session's scan (frame inventory / context)."""
        return self._session.scan

    # -- events out --------------------------------------------------------
    # Each registration returns an UNSUBSCRIBE callable so a notebook / the Qt
    # bridge / a remote client can detach without tearing down the session
    # (append-only listeners would otherwise leak across re-subscribes).  The
    # handle is idempotent — calling it twice is a no-op.
    def on_frame_completed(self, cb: Callable[[FrameEvent], None]) -> Callable[[], None]:
        return self._subscribe(self._frame_cbs, cb)

    def on_checkpoint_recoverable(self, cb):
        return self._subscribe(self._checkpoint_cbs, cb)

    def on_progress(self, cb: Callable[[ProgressEvent], None]) -> Callable[[], None]:
        return self._subscribe(self._progress_cbs, cb)

    def on_state_change(self, cb: Callable[[StateChangeEvent], None]) -> Callable[[], None]:
        return self._subscribe(self._state_cbs, cb)

    def _subscribe(self, registry: list, cb: Callable) -> Callable[[], None]:
        with self._lock:
            registry.append(cb)

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    registry.remove(cb)
                except ValueError:
                    pass            # already removed / never present — idempotent
        return _unsubscribe

    # -- internals ---------------------------------------------------------
    _OUTCOME_DISPOSITIONS = {
        FrameOutcome.COMPLETED: ItemDisposition.COMPLETED,
        FrameOutcome.FAILED: ItemDisposition.FAILED,
        FrameOutcome.CANCELLED_BEFORE_COMPLETION:
            ItemDisposition.CANCELLED_BEFORE_COMPLETION,
    }

    def _on_accepted(self, frame: Frame, publish_acceptance: Callable[[int], None]) -> int:
        """Caller-thread acceptance admission (the engine's ``accept_cb``).

        Invoked inside ``ReductionSession.submit`` in publication order — Future
        bound, the same undecided ticket queued, inventory staged, THEN this
        authority runs, ACCEPTED opens the worker and writer — so
        the new attempt's accepted/PENDING state is ledger-visible before any
        outcome, sink write or public completion callback for it can run.
        """
        dynamic = self._dynamic_accounting
        subject = int(frame.index)
        publisher = publish_acceptance
        if dynamic is not None:
            token = self._dynamic_submit_token
            if token is None:
                raise RuntimeError("dynamic acceptance lost its exact submit token")
            def publish_dynamic(ledger_attempt: int) -> None:
                self._dynamic_epoch_anchor = None
                self._dynamic_settled_epoch_anchor = None
                self._dynamic_epoch_seal = None
                self._dynamic_epoch_nexus_promoted = False
                self._dynamic_epoch_drained = False
                self._dynamic_epoch_xye_handoff = None
                self._dynamic_epoch_notified = False
                publish_acceptance(ledger_attempt)
            subject = token
            publisher = publish_dynamic
        authority = dynamic if dynamic is not None else self._accounting
        return authority.record_accepted(
            subject, publish_acceptance=publisher,
        )

    def record_persisted(self, receipts: Iterable[StageReceipt]) -> None:
        if self._dynamic_accounting is not None:
            raise RuntimeError(
                "dynamic persisted truth is owned only by the writer boundary"
            )
        batch = tuple(receipts)
        with self._projection_lock:
            self._accounting.record_persisted(batch)
            self._reconcile_locked({int(r.label) for r in batch})

    def record_durable(self, receipts: Iterable[StageReceipt]) -> None:
        if self._dynamic_accounting is not None:
            raise RuntimeError(
                "dynamic durable truth is owned only by the writer boundary"
            )
        batch = tuple(receipts)
        with self._projection_lock:
            self._accounting.record_durable(batch)
            self._reconcile_locked({int(r.label) for r in batch})

    def record_publication_dropped(self, label: int, mode: ResultMode, *,
                                   expected_revision: int) -> None:
        if self._dynamic_accounting is not None:
            raise RuntimeError(
                "dynamic publication drop is owned only by the writer boundary"
            )
        with self._projection_lock:
            self._accounting.record_publication_dropped(
                label, mode, expected_revision=expected_revision)
            self._reconcile_locked({int(label)})

    def _fenced_locked(self, label: int) -> set[ResultMode]:
        return (self._blocked.get(label, set()) | self._pending.get(label, set()))

    def _reconcile_locked(self, labels: Iterable[int]) -> None:
        """Publish each label's COMPLETE projection in ONE atomic replacement."""
        store = self._record_store
        if store is None:
            return
        labels = tuple(int(label) for label in labels)
        projections = self._accounting._target_projections(labels)
        for label in labels:
            projection = projections[label]
            fenced = self._fenced_locked(label)
            hydratable: list[tuple[str, str]] = []
            durable: list[tuple[str, str]] = []
            dropped: list[tuple[str, str]] = []
            for mode in self._accounting.required_modes:
                if mode in fenced:
                    continue
                key = (mode.kind, mode.key)
                if mode in projection.publication_dropped:
                    dropped.append(key)
                    continue
                applies = self._accounting.targets_by_mode.get(mode, frozenset())
                if any((mode, target) in projection.persisted
                       for target in self._store_targets.get(mode, applies)):
                    hydratable.append(key)          # this store can recover it
                if applies and all((mode, target) in projection.durable
                                   for target in applies):
                    durable.append(key)             # EVERY applicable target
            try:
                store.replace_projection(label, hydratable=hydratable,
                                         durable=durable, dropped=dropped)
            except Exception:
                # Fail toward retention: re-fence what we could not publish.
                logger.exception("ScanSession store projection publish failed")
                self._blocked.setdefault(label, set()).update(
                    self._accounting.required_modes)
    def _clear_projection_locked(self, label: int,
                                 modes: Iterable[ResultMode]) -> None:
        modes = tuple(modes)
        if not modes:
            return
        self._blocked.setdefault(label, set()).update(modes)
        self._reconcile_locked((label,))
    def _settle_locked(self, label: int) -> None:
        settled = self._pending.pop(label, set())
        blocked = self._blocked.get(label)
        if blocked is not None:
            blocked -= settled
            if not blocked:
                self._blocked.pop(label, None)
    def _on_outcome(self, receipt: FrameOutcomeReceipt) -> None:
        """Writer-thread per-item compute outcome → the stage ledger.  A
        COMPLETED outcome mints new result revisions for exactly the produced
        modes; FAILED/CANCELLED_BEFORE_COMPLETION are typed terminal
        dispositions with no revision (prior durable state stays truthful)."""
        mode_1d, mode_2d = _dimension_modes(self._mode_key)
        produced: list[ResultMode] = []
        if receipt.outcome is FrameOutcome.COMPLETED:
            if receipt.produced_1d:
                produced.append(ResultMode.one_d(mode_1d))
            if receipt.produced_2d:
                produced.append(ResultMode.two_d(mode_2d))
            produced.extend(map(ResultMode.two_d, receipt.produced_extra_2d))
        label = int(receipt.frame_index)
        with self._projection_lock:
            affected = tuple(produced) or tuple(
                mode for mode in self._accounting.required_modes
                if self._accounting.current_revision(label, mode) >= 1)
            before = {mode: self._accounting.current_revision(label, mode)
                      for mode in affected}
            self._clear_projection_locked(label, affected)
            self._accounting.record_outcome(
                label,
                self._OUTCOME_DISPOSITIONS[receipt.outcome],
                produced=produced,
                error=receipt.error,
                attempt=receipt.attempt,
            )
            minted = {mode for mode in affected
                      if self._accounting.current_revision(label, mode)
                      != before[mode]}
            if minted:
                self._pending.setdefault(label, set()).update(minted)
            unchanged = set(affected) - minted
            if unchanged:
                blocked = self._blocked.get(label)
                if blocked is not None:
                    blocked -= unchanged
                    if not blocked:
                        self._blocked.pop(label, None)
                self._reconcile_locked((label,))

    def _produced_modes(self, receipt: FrameOutcomeReceipt) -> tuple[ResultMode, ...]:
        mode_1d, mode_2d = _dimension_modes(self._mode_key)
        modes = []
        if receipt.produced_1d:
            modes.append(ResultMode.one_d(mode_1d))
        if receipt.produced_2d:
            modes.append(ResultMode.two_d(mode_2d))
        modes.extend(map(ResultMode.two_d, receipt.produced_extra_2d))
        return tuple(modes)

    def _on_dynamic_outcome(self, receipt: FrameOutcomeReceipt) -> None:
        dynamic = self._dynamic_accounting
        if dynamic is None or receipt.attempt is None:
            raise RuntimeError("dynamic outcome has no exact ledger attempt")
        token = dynamic.token_for_ledger_attempt(
            int(receipt.frame_index), receipt.attempt,
        )
        produced = self._produced_modes(receipt)
        label = int(receipt.frame_index)
        with self._projection_lock:
            affected = produced or tuple(
                mode for mode in self._accounting.required_modes
                if self._accounting.current_revision(label, mode) >= 1
            )
            self._clear_projection_locked(label, affected)
            if receipt.outcome is FrameOutcome.COMPLETED:
                dynamic.record_completed(token, produced=produced)
                if produced:
                    self._pending.setdefault(label, set()).update(produced)
            elif receipt.outcome is FrameOutcome.FAILED:
                dynamic.record_failed(
                    token, error=receipt.error or "dynamic reduction failed",
                    retryable=not self._dynamic_stop_requested,
                )
            else:
                dynamic.record_cancelled(
                    token, reason=receipt.error or "dynamic reduction cancelled",
                )

    def _on_dynamic_written(
        self, frame: Frame, reduction: Any, ledger_attempt: int | None,
    ) -> None:
        dynamic = self._dynamic_accounting
        if dynamic is None or ledger_attempt is None:
            raise RuntimeError("dynamic write has no exact ledger attempt")
        token = dynamic.token_for_ledger_attempt(int(frame.index), ledger_attempt)
        mode_1d, mode_2d = _dimension_modes(self._mode_key)
        modes = []
        if getattr(reduction, "result_1d", None) is not None:
            modes.append(ResultMode.one_d(mode_1d))
        if getattr(reduction, "result_2d", None) is not None:
            modes.append(ResultMode.two_d(mode_2d))
        modes.extend(map(
            ResultMode.two_d, getattr(reduction, "extra_results_2d", None) or (),
        ))
        dynamic.record_written(token, modes=modes)

    def _on_dynamic_nexus_batch_settled(self, count: int) -> None:
        if type(count) is not int or count < 1:
            raise ValueError("settled batch count must be a positive exact int")
        threshold = self._dynamic_nexus_checkpoint_threshold
        nexus = self._dynamic_nexus_sink
        if threshold is None or nexus is None:
            raise RuntimeError("dynamic Nexus checkpoint owner is absent")
        self._dynamic_nexus_checkpoint_count += count
        if self._dynamic_nexus_checkpoint_count < threshold:
            return
        nexus.flush(force=True)
        self._dynamic_nexus_checkpoint_count = 0

    def _on_dynamic_batch_settled(
        self, receipt: WriterBatchSettlementReceipt,
    ) -> None:
        if type(receipt) is not WriterBatchSettlementReceipt:
            raise TypeError(
                "dynamic batch settlement requires an exact writer receipt"
            )
        dynamic = self._dynamic_accounting
        authority = self._dynamic_batch_settlement_authority_cb
        if dynamic is None or authority is None:
            raise RuntimeError("dynamic batch settlement owner is absent")
        authority(DynamicBatchSettlementReceipt(tuple(
            dynamic.token_for_ledger_attempt(
                item.frame_index, item.ledger_attempt,
            )
            for item in receipt.items
        )))

    def _record_checkpoint_recoverable(
        self, owner_token, checkpoint, receipts, drops,
        frame_labels, thumbnail_labels,
    ) -> None:
        if owner_token is not self._dynamic_owner_token:
            raise RuntimeError("checkpoint recovery requires the exact run owner")
        store = self._record_store
        if store is None:
            return
        frames, thumbnails = set(frame_labels), set(thumbnail_labels)
        grouped: dict[int, dict[tuple[str, str], int]] = {}
        for receipt in receipts:
            grouped.setdefault(int(receipt.label), {})[
                (receipt.mode.kind, receipt.mode.key)
            ] = int(receipt.revision)
        absent: dict[int, set[tuple[str, str]]] = {}
        for receipt in drops:
            absent.setdefault(int(receipt.label), set()).add(
                (receipt.mode.kind, receipt.mode.key))
        recovered = []
        with self._projection_lock:
            for label in sorted(set(grouped) | set(absent)):
                revisions = grouped.get(label, {})
                expected = store.get(label)
                if expected is not None and store._mark_checkpoint_recoverable(
                    label, expected=expected, revisions=revisions,
                    frame_verified=(label in frames),
                    thumbnail_verified=label in thumbnails,
                    verified_absent=absent.get(label, ()),
                ):
                    recovered.append(label)
            store._authorize_checkpoint_hydration(checkpoint)
        if not recovered:
            return
        event = CheckpointRecoveryEvent(tuple(sorted(recovered)))
        with self._lock:
            callbacks = tuple(self._checkpoint_cbs)
        for callback in callbacks:
            try:
                callback(event)
            except Exception:
                logger.exception("checkpoint recovery listener raised")

    def _record_checkpoint_revoked(self, owner_token) -> None:
        if owner_token is not self._dynamic_owner_token:
            raise RuntimeError("checkpoint revocation requires the exact run owner")
        if self._record_store is not None:
            self._record_store._revoke_checkpoint_recovery()

    def _record_written(self, event: FrameEvent) -> None:
        """The TOP-LEVEL sink hook returned successfully for this event.

        Certifies the event's exact modes and records the label in the
        historical write identity behind ``frames_completed`` — so it runs even
        for a result with no modes.  Guarded like the record-store upsert: an
        accounting error is logged, never allowed to turn a successful write
        into a run failure."""
        mode_1d, mode_2d = _dimension_modes(event.mode_key)
        modes: list[ResultMode] = []
        if event.result_1d is not None:
            modes.append(ResultMode.one_d(mode_1d))
        if event.result_2d is not None:
            modes.append(ResultMode.two_d(mode_2d))
        modes.extend(map(ResultMode.two_d, event.extra_results_2d or ()))
        try:
            self._accounting.record_written(event.frame_index, modes)
        except Exception:
            logger.exception("ScanSession stage-accounting record_written failed")

    def _on_completed(self, frame: Frame, reduction: Any) -> None:
        """Writer-thread completion hook (called by _EventSink after the sink
        write).  Builds the immutable FrameEvent + advances completion progress.
        A listener exception is caught — it must never escape the writer loop."""
        with self._lock:
            generation = self._generation
            cbs = tuple(self._frame_cbs)
        event = FrameEvent(
            frame_index=int(getattr(reduction, "frame_index", getattr(frame, "index", -1))),
            mode_key=self._mode_key,
            # Freeze the shared result arrays read-only + the metadata into a
            # read-only view, so a listener can't retroactively corrupt the
            # already-written/cached data (the event is the bridge's sole data
            # contract — it must be tamper-evident).  Both are zero-copy.
            result_1d=_freeze_result_arrays(getattr(reduction, "result_1d", None)),
            result_2d=_freeze_result_arrays(getattr(reduction, "result_2d", None)),
            metadata=MappingProxyType(dict(getattr(reduction, "metadata", {}) or {})),
            generation=generation,
            timestamp=time.time(),
            extra_results_2d=_frozen_extra_results(reduction),
        )
        if self._dynamic_accounting is None:
            self._record_written(event)
        started = time.perf_counter() if self._perf_enabled else 0.0
        self._upsert_record_store(frame, reduction, event)
        self._perf_add("session_record_upsert", started)
        started = time.perf_counter() if self._perf_enabled else 0.0
        for cb in cbs:
            try:
                cb(event)
            except Exception:
                logger.exception("ScanSession.on_frame_completed listener raised")
        self._perf_add("session_frame_listeners", started)
        started = time.perf_counter() if self._perf_enabled else 0.0
        self._emit_progress()
        self._perf_add("session_progress_listeners", started)

    def _perf_add(self, key: str, started: float) -> None:
        if not self._perf_enabled:
            return
        self._perf_values[key] = self._perf_values.get(key, 0.0) + max(
            0.0, time.perf_counter() - started,
        )

    @property
    def recorded_angular_support(self) -> str | None:
        """The output's recorded “Record angular coverage” choice as this Run opened it ("off", "on"; None when the
        Run creates its 1-D rows): an appending Run keeps it whatever it asked (COVERAGE-SUPPORT-20261013)."""
        return getattr(getattr(self, "_session", None), "recorded_angular_support", None)

    def perf_snapshot(self) -> dict[str, float]:
        """Return writer-side timings without exposing mutable state."""
        values = dict(self._perf_values)
        engine_snapshot = getattr(self._session, "perf_snapshot", None)
        if callable(engine_snapshot):
            values.update(engine_snapshot())
        snapshot = getattr(self._user_sink, "perf_snapshot", None)
        if callable(snapshot):
            values.update(snapshot())
        return values

    def _mint_write_receipts_locked(self, label: int) -> None:
        """The write IS the durability boundary: EXACTLY one declared target/mode."""
        if not self._record_store_persisted_on_write:
            return
        receipts = [self._accounting.receipt(label, mode, target)
                    for mode, targets in self._write_targets.items()
                    for target in targets
                    if self._accounting.current_revision(label, mode) >= 1]
        if receipts:
            self._accounting.record_durable(receipts)
    def _published_ring_geometry(self, frame, label):
        if self._ring_geometry is None:
            return None
        from xrd_tools.core.scan import FrameGeometry
        snapshot = self._ring_geometry
        wavelength = self._ring_wavelengths.get(int(label), snapshot['wavelength'])
        if wavelength != snapshot['wavelength']:
            snapshot = MappingProxyType({**snapshot, 'wavelength': wavelength})
        return FrameGeometry(rot1=snapshot['rot1'], rot2=snapshot['rot2'], rot3=snapshot['rot3'],
            incident_angle=getattr(getattr(frame, 'geometry', None), 'incident_angle', None), poni=snapshot)

    def _upsert_record_store(self, frame: Frame, reduction: Any,
                             event: FrameEvent) -> None:
        if self._record_store is None:
            return
        mode_1d, mode_2d = _dimension_modes(event.mode_key)
        try:
            facts = dict(
                label=event.frame_index,
                geometry=self._published_ring_geometry(frame, event.frame_index),
                metadata_raw=event.metadata,
                metadata_numeric=getattr(frame, "metadata_numeric", None),
                incident_angle=getattr(getattr(frame, "geometry", None), "incident_angle", None),
                source_path=getattr(frame, "source_path", None),
                source_frame_index=getattr(frame, "source_frame_index", None),
                thumbnail=getattr(reduction, "thumbnail", None),
                mask_baked=bool(getattr(reduction, "_thumbnail_mask_baked", False)),
                extra={"detector_shape": tuple(np.asarray(frame.image).shape)}
                if frame.image is not None and np.asarray(frame.image).ndim == 2 and all(np.asarray(frame.image).shape) else {},
            )
            view = FrameView.from_results(
                result_1d=event.result_1d, result_2d=event.result_2d, **facts,
                angular_support=(getattr(reduction, "angular_support_1d", None)
                                 if event.result_1d is not None
                                 and event.result_1d is getattr(reduction, "result_1d", None) else None),
            )
            record = FrameRecord.from_view(view, mode_1d=mode_1d, mode_2d=mode_2d)
            for key, extra in (event.extra_results_2d or {}).items():
                # A companion joins the SAME record under its own mode key; the
                # primary stays the active mode (ADR-0003: records are the union).
                record = record.with_result_2d(
                    key, FrameView.from_results(result_2d=extra, **facts),
                    make_active=False,
                )
        except Exception:
            logger.exception("ScanSession record_store view build failed")
            raise
        label = int(event.frame_index)
        with self._projection_lock:
            try:
                stored = self._record_store.upsert(
                    record,
                    source_identity=getattr(frame, "source_identity", None),
                )
                if self._dynamic_accounting is not None:
                    revisions = {
                        (mode.kind, mode.key):
                        self._accounting.current_revision(label, mode)
                        for mode in self._accounting.required_modes
                        if ((mode.kind == "1d" and event.result_1d is not None)
                            or (mode.kind == "2d" and (
                                event.result_2d is not None
                                if mode.key == mode_2d
                                else mode.key in (event.extra_results_2d or ())
                            )))
                    }
                    self._record_store._bind_checkpoint_revisions(
                        label, expected=stored, revisions=revisions,
                    )
            except Exception:
                logger.exception("ScanSession record_store upsert failed")
                raise
            self._settle_locked(label)
            try:
                self._mint_write_receipts_locked(label)
            except Exception:
                logger.exception("ScanSession write-boundary receipts failed")
            self._reconcile_locked((label,))

    def _emit_progress(self) -> None:
        # Both totals are DERIVED identity projections (§4.1), read straight
        # from the ledger: absolute, monotonic, and immune to re-feed inflation.
        submitted = self._accounting.accepted_label_count()
        completed = self._accounting.written_label_count()
        with self._lock:
            cbs = tuple(self._progress_cbs)
        try:
            total = len(self._session.scan)
        except Exception:
            total = None
        event = ProgressEvent(submitted=submitted, completed=completed, total=total)
        for cb in cbs:
            try:
                cb(event)
            except Exception:
                logger.exception("ScanSession.on_progress listener raised")

    def _emit_state(self) -> None:
        event = StateChangeEvent(is_running=self.is_running, is_paused=self.is_paused)
        with self._lock:
            cbs = tuple(self._state_cbs)
        for cb in cbs:
            try:
                cb(event)
            except Exception:
                logger.exception("ScanSession.on_state_change listener raised")
