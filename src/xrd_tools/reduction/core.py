"""Scan/frame-oriented headless reduction primitives.

The intent of this module is to give GUIs and notebooks one small, stable
surface for common reduction jobs while keeping the numerical work in
``xrd_tools.integrate``.  xdart should eventually build these objects
from its UI state and display the returned results, rather than owning
integration loops itself.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import logging
import os
import queue
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum
from numbers import Real
from types import MappingProxyType
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Protocol, runtime_checkable
from uuid import uuid4

import h5py
import numpy as np

from xrd_tools.core.containers import (
    IntegrationResult1D,
    IntegrationResult2D,
    PONI,
)
from xrd_tools.core.frame_view import DEFAULT_MODE_KEY
from xrd_tools.core.invalid import combine_detector_masks, detector_value_mask
from xrd_tools.core.metadata import ScanMetadata, resolve_monitor_norm
from xrd_tools.core.scan import (
    FrameSource as CoreFrameSource,
    ImageLoader,
    MaskSpec as CoreMaskSpec,
    Scan as CoreScan,
    ScanFrame,
)
from xrd_tools.core.strictness import (
    GIAllDummyError,
    MissingNormalizationError,
    StrictnessError,
    StrictPolicy,
)
from xrd_tools.io.export import write_xye
from xrd_tools.io.finite_artifact import (
    FiniteArtifactRequest,
    FiniteCandidateBinding,
    FiniteSeedBinding,
)
from xrd_tools.io.image import read_image
from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK
from xrd_tools.io.nexus import (
    open_nexus_writer,
    open_nexus_image_stack,
    resolve_stack_compression,
)
from xrd_tools.io.record_writer import (
    NexusRecordWriter,
    RecordWrite,
    ResultMode,
    WriterFinalization,
    WriterOutcome,
    WriterTransactionBinding,
    PreparedManifestAdmission,
)
from xrd_tools.io.append import (
    AppendCommittedPrefix,
    AppendDecision,
    AppendDisposition,
    AppendIntent,
    AppendPreflight,
    AppendPreflightCleanupError,
    AppendPreflightState,
    AppendRefused,
    begin_same_run_lineage,
    extend_same_run_lineage,
    prepare_append_preflight,
    seal_append_epoch,
    truncate_append_epoch,
)
from xrd_tools.io.output_transaction import (
    LeaseOwner,
    OutputReceiptCapability,
    OutputReceiptCapabilityProvider,
    OwnerToken,
    StreamSeedMode,
    StreamTerminal,
    TargetSnapshot,
    TransactionPhase,
    TransactionSnapshot,
    XyeSnapshot,
    get_output_transaction_coordinator,
)
from xrd_tools.io.processed_scan_id import (
    require_current_output_path,
    is_current_processed_xdart_path,
    require_current_writable_processed_groups,
)
from xrd_tools.io.output_path import is_artifact_family

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # C4 — tighter Scan.integrator type without forcing the import
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

ProgressCallback = Callable[["ReductionProgress"], None]


def supports_durable_xye_receipts(value: object) -> bool:
    """Probe the public, typed durable-XYE receipt capability contract."""
    if not isinstance(value, OutputReceiptCapabilityProvider):
        return False
    capabilities = value.output_receipt_capabilities
    return (
        isinstance(capabilities, frozenset)
        and all(isinstance(item, OutputReceiptCapability) for item in capabilities)
        and OutputReceiptCapability.DURABLE_XYE in capabilities
    )


class OutputSinkKind(str, Enum):
    """Typed description of output families present in a sink graph."""

    MEMORY = "memory"
    NEXUS = "nexus"
    XYE = "xye"


class NexusTerminalDisposition(str, Enum):
    COMMITTED = "committed"
    ABORTED = "aborted"


@dataclass(frozen=True, slots=True)
class NexusTerminalResult:
    """Detached, validated H23 terminal truth returned by a Nexus sink."""

    disposition: NexusTerminalDisposition
    transaction: TransactionSnapshot
    commit_identity: StreamTerminal | None = None

    def __post_init__(self) -> None:
        if type(self.transaction) is not TransactionSnapshot:
            raise TypeError("Nexus terminal result requires a TransactionSnapshot")
        if self.disposition is NexusTerminalDisposition.COMMITTED:
            if self.transaction.phase is not TransactionPhase.COMMITTED:
                raise ValueError("committed Nexus result requires COMMITTED transaction")
            if type(self.commit_identity) is not StreamTerminal:
                raise ValueError("committed Nexus result requires exact StreamTerminal")
            return
        if self.disposition is NexusTerminalDisposition.ABORTED:
            if self.transaction.phase is not TransactionPhase.ABORTED:
                raise ValueError("aborted Nexus result requires ABORTED transaction")
            if self.commit_identity is not None:
                raise ValueError("aborted Nexus result cannot carry commit identity")
            return
        raise ValueError("unknown Nexus terminal disposition")


@runtime_checkable
class OutputSinkKindProvider(Protocol):
    @property
    def output_sink_kinds(self) -> frozenset[OutputSinkKind]: ...


@runtime_checkable
class OutputSinkChildrenProvider(Protocol):
    """Public immutable delegation edge for a composite/proxy sink graph."""

    @property
    def output_sink_children(self) -> tuple[object, ...]: ...


class UnclassifiedOutputSinkGraph(TypeError):
    """A sink graph has no complete public output-family classification."""


def classify_output_sink_graph(value: object) -> frozenset[OutputSinkKind]:
    """Recursively classify the actual public sink graph at admission time."""
    active: set[int] = set()

    def visit(node: object) -> set[OutputSinkKind]:
        if node is None:
            return set()
        identity = id(node)
        if identity in active:
            raise UnclassifiedOutputSinkGraph("output sink graph contains a cycle")
        active.add(identity)
        try:
            if isinstance(node, OutputSinkChildrenProvider):
                children = node.output_sink_children
                if type(children) is not tuple:
                    raise UnclassifiedOutputSinkGraph(
                        "output_sink_children must be an immutable tuple"
                    )
                kinds: set[OutputSinkKind] = set()
                for child in children:
                    kinds.update(visit(child))
                return kinds
            if not isinstance(node, OutputSinkKindProvider):
                raise UnclassifiedOutputSinkGraph(
                    f"sink {type(node).__name__} has no public output requirement"
                )
            kinds = node.output_sink_kinds
            if (not isinstance(kinds, frozenset)
                    or not all(isinstance(item, OutputSinkKind) for item in kinds)):
                raise UnclassifiedOutputSinkGraph(
                    "output_sink_kinds must be a typed frozenset"
                )
            return set(kinds)
        finally:
            active.remove(identity)

    return frozenset(visit(value))


def requires_active_xye_output(value: object) -> bool:
    """Return whether a public sink graph contains an active XYE writer."""
    try:
        kinds = classify_output_sink_graph(value)
    except UnclassifiedOutputSinkGraph:
        return False
    return OutputSinkKind.XYE in kinds

# H10 §14.3 admission-lifecycle trace: OFF unless ``XDART_H10_ADMISSION_TRACE``
# names a file to append to (no default location, so an unset gate writes
# nowhere).  One tab-separated ``monotonic  thread  event  k=v`` line per event
# makes the submit/publication/worker/writer/sink/pool order readable for one
# frame identity.  Diagnostic only: no state, no owner, no public API.
_ADMISSION_TRACE_ENV = "XDART_H10_ADMISSION_TRACE"
_TRACE_UNREPRESENTABLE = "<unrepresentable>"


def _admission_trace(event: str, **fields: Any) -> None:
    """Append one diagnostic event line — fire-and-forget (§19.4).

    A trace never raises because of the DATA it was given: each field is
    formatted under its own guard and a value whose ``__repr__`` raises becomes
    one stable marker, so hostile data can neither escape nor replace the
    failure the caller must see.  The COMPLETE body then runs under ONE outer
    ``BaseException`` guard, so an interrupt inside optional trace machinery
    changes no lifecycle fact; outside it, interrupts behave normally."""
    try:
        if not (path := os.environ.get(_ADMISSION_TRACE_ENV)):
            return
        parts = [f"{time.monotonic():.6f}", f"thread={threading.get_ident()}", event]
        for key, value in fields.items():
            try:
                parts.append(f"{key}={value!r}")
            except BaseException:        # hostile field data, not a run failure
                parts.append(f"{key}={_TRACE_UNREPRESENTABLE}")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\t".join(parts) + "\n")
    except BaseException:  # a diagnostic may never change a lifecycle fact
        pass


class GIFreezeError(ValueError):
    """Raised when the GI output-range freeze pre-pass cannot produce a grid.

    Subclasses :class:`ValueError` so existing broad ``except ValueError``
    callers still catch it, while letting GUIs translate this *specific* GI
    failure (a blank or degenerate scout frame) into actionable guidance
    without matching on the message text.
    """


class GIFreezeCancelled(RuntimeError):
    """Raised when Stop arrives while a GI output's grid is being computed, before any worker or writer starts
    (GI-CORRECTIONS-1222 choice 8, Codex: "Check for cancellation between pose/energy states and output projections.
    Let the current native calculation finish, then stop before starting another one or opening the writer")."""


class GIFrameMotorError(ValueError):
    """A reached frame cannot supply the configured incidence motor."""


def _gi_freeze_check(cancelled: Callable[[], bool] | None) -> None:
    """Stop the GI freeze between its native calculations when ``cancelled`` says so."""
    if cancelled is not None and cancelled():
        raise GIFreezeCancelled("stopped while the grazing-incidence grid was being computed")


def poni_to_integrator(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.integrate.calibration import poni_to_integrator as _impl

    return _impl(*args, **kwargs)


def poni_to_fiber_integrator(*args: Any, **kwargs: Any) -> Any:
    from xrd_tools.integrate.calibration import (
        poni_to_fiber_integrator as _impl,
    )

    return _impl(*args, **kwargs)

_REINTEGRATE_SCAN_MARKER = object()
def _accepted_reintegrate_fi(scan: Any) -> Any | None:
    from xrd_tools.integrate.gid import _xrd_fiber_integrator_type
    return scan.integrator if scan.extra.get("_reintegrate_marker") is _REINTEGRATE_SCAN_MARKER and type(scan.integrator) is _xrd_fiber_integrator_type() else None


def _validate_poni_integrator_identity(poni: PONI, integrator: Any) -> None:
    """Refuse a split GI calibration authority before reduction starts.

    A detector-config-backed integrator may carry state that a flat ``PONI``
    cannot reconstruct (pixel geometry, sensor, and parallax), so GI is allowed
    to use the supplied integrator.  Its common geometry and detector identity
    must nevertheless be exactly the same as ``scan.poni``: the latter remains
    a persisted calibration and metadata authority.
    """

    expected_geometry = {
        name: float(getattr(poni, name))
        for name in ("dist", "poni1", "poni2", "rot1", "rot2", "rot3")
    }
    actual_geometry: dict[str, float] = {}
    for name in expected_geometry:
        try:
            actual_geometry[name] = float(getattr(integrator, name))
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"scan.integrator has no valid {name} calibration value"
            ) from exc
    mismatches = [
        name
        for name, expected in expected_geometry.items()
        if not np.isfinite(expected)
        or not np.isfinite(actual_geometry[name])
        or actual_geometry[name] != expected
    ]

    expected_wavelength = float(poni.wavelength)
    expected_wavelength = (
        None if expected_wavelength == 0.0 else expected_wavelength
    )
    try:
        actual_wavelength = getattr(integrator, "wavelength")
        actual_wavelength = (
            None if actual_wavelength is None else float(actual_wavelength)
        )
        actual_wavelength = (
            None if actual_wavelength == 0.0 else actual_wavelength
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "scan.integrator has no valid wavelength calibration value"
        ) from exc
    if (
        expected_wavelength is not None
        and not np.isfinite(expected_wavelength)
    ) or (
        actual_wavelength is not None
        and not np.isfinite(actual_wavelength)
    ) or actual_wavelength != expected_wavelength:
        mismatches.append("wavelength")

    try:
        expected_detector = poni_to_integrator(poni).detector
        actual_detector = integrator.detector
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "scan.integrator has no valid detector calibration identity"
        ) from exc
    if type(actual_detector) is not type(expected_detector):
        mismatches.append("detector")

    if mismatches:
        raise ValueError(
            "scan.integrator and scan.poni calibration disagree: "
            + ", ".join(mismatches)
        )


def integrate_1d(*args: Any, **kwargs: Any) -> IntegrationResult1D:
    from xrd_tools.integrate.single import integrate_1d as _impl

    return _impl(*args, **kwargs)


def integrate_radial(*args: Any, **kwargs: Any) -> IntegrationResult1D:
    from xrd_tools.integrate.single import integrate_radial as _impl

    return _impl(*args, **kwargs)


def integrate_2d(*args: Any, **kwargs: Any) -> IntegrationResult2D:
    from xrd_tools.integrate.single import integrate_2d as _impl

    return _impl(*args, **kwargs)


def integrate_gi_1d(*args: Any, **kwargs: Any) -> IntegrationResult1D:
    from xrd_tools.integrate.gid import integrate_gi_1d as _impl

    return _impl(*args, **kwargs)


def integrate_gi_2d(*args: Any, **kwargs: Any) -> IntegrationResult2D:
    from xrd_tools.integrate.gid import integrate_gi_2d as _impl

    return _impl(*args, **kwargs)


def integrate_gi_exitangles(*args: Any, **kwargs: Any) -> IntegrationResult2D:
    from xrd_tools.integrate.gid import integrate_gi_exitangles as _impl

    return _impl(*args, **kwargs)


def integrate_gi_exitangles_1d(*args: Any, **kwargs: Any) -> IntegrationResult1D:
    from xrd_tools.integrate.gid import integrate_gi_exitangles_1d as _impl

    return _impl(*args, **kwargs)


def integrate_gi_polar(*args: Any, **kwargs: Any) -> IntegrationResult2D:
    from xrd_tools.integrate.gid import integrate_gi_polar as _impl

    return _impl(*args, **kwargs)


def integrate_gi_polar_1d(*args: Any, **kwargs: Any) -> IntegrationResult1D:
    from xrd_tools.integrate.gid import integrate_gi_polar_1d as _impl

    return _impl(*args, **kwargs)


def integrate_gi_azimuthal_1d(*args: Any, **kwargs: Any) -> IntegrationResult1D:
    from xrd_tools.integrate.gid import integrate_gi_azimuthal_1d as _impl

    return _impl(*args, **kwargs)


@dataclass(slots=True)
class CancelToken:
    """Small cancellation primitive shared by GUI and headless callers."""

    cancelled: bool = False

    def cancel(self) -> None:
        self.cancelled = True


def _cancel_requested(token: Any | None) -> bool:
    """Query an exact Event or the bounded legacy cancellation protocol."""
    if token is None:
        return False
    if type(token) is threading.Event:
        return token.is_set()
    cancelled, cancel = getattr(token, "cancelled", None), getattr(token, "cancel", None)
    if type(cancelled) is not bool or not callable(cancel): raise TypeError("cancellation token must expose exact bool cancelled and callable cancel")
    return cancelled


def _request_cancel(token: Any) -> None:
    """Request cancellation without wrapping or replacing caller identity."""
    if type(token) is threading.Event:
        token.set()
    else:
        _cancel_requested(token); token.cancel()


# Architecture-v2 canonical aliases: the reduction-facing names resolve to
# the headless core contracts in ``xrd_tools.core.scan`` (the duplicate
# legacy definitions were deleted in the 1.0 monorepo migration, S4).
Frame = ScanFrame
MaskSpec = CoreMaskSpec
FrameSource = CoreFrameSource
Scan = CoreScan


@dataclass(slots=True)
class Integration1DPlan:
    """1D integration settings for one reduction output."""

    npt: int = 1000
    unit: str = "q_A^-1"
    method: str = "csr"
    radial_range: tuple[float, float] | None = None
    azimuth_range: tuple[float, float] | None = None
    monitor_key: str | None = None
    error_model: str | None = None
    polarization_factor: float | None = None
    # Azimuthal Mode A (unit='chi_deg') only: the radial sampling across the
    # q (or 2theta) band the I-vs-chi profile is pooled over.  ``npt`` is the
    # chi-bin count; this is the band resolution.  Ignored by the radial path.
    npt_rad: int = 1000
    # S-4: chi_offset re-added to the chi OUTPUT axis of a Mode-A (chi_deg)
    # reduction, mirroring Integration2DPlan.azimuth_offset -- so the written 1D
    # chi axis matches the 2D cake chi instead of the raw pyFAI frame.  Ignored by
    # the radial (q/2theta) path.
    azimuth_offset: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.npt <= 0:
            raise ValueError(f"Integration1DPlan.npt must be > 0; got {self.npt}")
        if self.npt_rad <= 0:
            raise ValueError(
                f"Integration1DPlan.npt_rad must be > 0; got {self.npt_rad}")
        if "_detector_mask_is_bound" in self.extra:
            raise ValueError(
                "Integration1DPlan.extra reserves _detector_mask_is_bound"
            )


@dataclass(slots=True)
class Integration2DPlan:
    """2D integration settings for one reduction output."""

    npt_rad: int = 1000
    npt_azim: int = 360
    unit: str = "q_A^-1"
    method: str = "csr"
    radial_range: tuple[float, float] | None = None
    azimuth_range: tuple[float, float] | None = None
    azimuth_offset: float = 0.0
    monitor_key: str | None = None
    error_model: str | None = None
    polarization_factor: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.npt_rad <= 0 or self.npt_azim <= 0:
            raise ValueError(
                "Integration2DPlan.npt_rad and npt_azim must both be > 0; "
                f"got ({self.npt_rad}, {self.npt_azim})"
            )
        if "_detector_mask_is_bound" in self.extra:
            raise ValueError(
                "Integration2DPlan.extra reserves _detector_mask_is_bound"
            )


class GI1DMode(str, Enum):
    """Supported grazing-incidence 1D output coordinates."""

    Q_TOTAL = "q_total"
    Q_IP = "q_ip"
    Q_OOP = "q_oop"
    EXIT_ANGLE = "exit_angle"
    CHI_GI = "chi_gi"


class GI2DMode(str, Enum):
    """Supported grazing-incidence 2D output coordinates."""

    QIP_QOOP = "qip_qoop"
    Q_CHI = "q_chi"
    EXIT_ANGLES = "exit_angles"


@dataclass(frozen=True, slots=True)
class GIMode:
    """Grazing-incidence reduction parameters.

    When present on a :class:`ReductionPlan`, ``run_reduction`` builds a
    pyFAI :class:`FiberIntegrator` from ``scan.poni`` + these settings
    and dispatches to :func:`integrate_gi_1d` / :func:`integrate_gi_2d`
    instead of the standard pyFAI integrator path.

    Encoding the GI parameters as a single optional sum-type field
    (rather than a ``gi: bool`` flag with five sibling fields) means
    invalid configurations like ``gi=False, gi_incident_angle=2.5``
    aren't representable.
    """

    incident_angle: float | None = None
    incidence_motor: str | None = None
    tilt_angle: float = 0.0
    sample_orientation: int = 1
    method: str = "cython"
    mode_1d: GI1DMode | str = GI1DMode.Q_TOTAL
    mode_2d: GI2DMode | str = GI2DMode.QIP_QOOP
    npt_oop: int | None = None
    gi_exit_angle_convention: str = "xdart_reflection_qoop_v1"

    def __post_init__(self) -> None:
        from xrd_tools.corrections.grazing import (  # noqa: PLC0415
            validate_gi_exit_angle_convention,
        )
        object.__setattr__(self, "mode_1d", _coerce_gi_1d_mode(self.mode_1d))
        object.__setattr__(self, "mode_2d", _coerce_gi_2d_mode(self.mode_2d))
        object.__setattr__(
            self,
            "gi_exit_angle_convention",
            validate_gi_exit_angle_convention(self.gi_exit_angle_convention),
        )
        if self.incident_angle is not None:
            object.__setattr__(self, "incident_angle", float(self.incident_angle))
        if self.npt_oop is not None and int(self.npt_oop) <= 0:
            raise ValueError(f"GIMode.npt_oop must be > 0; got {self.npt_oop}")
        if self.npt_oop is not None:
            object.__setattr__(self, "npt_oop", int(self.npt_oop))


@dataclass(slots=True)
class ReductionPlan:
    """Reduction settings — the *content* of a reduction job.

    Execution policy (``chunk_size``, ``clear_frame_images``) lives on
    :func:`run_reduction` instead, so the same plan can be saved once
    and run with different chunking on different scans.
    """

    integration_1d: Integration1DPlan | None = field(default_factory=Integration1DPlan)
    integration_2d: Integration2DPlan | None = None
    gi: GIMode | None = None
    mask: np.ndarray | MaskSpec | None = None
    threshold_min: float | None = None
    threshold_max: float | None = None
    # Exclude all native ceiling values per frame. Manual thresholds take
    # precedence; only static masks determine integration geometry.
    mask_saturation: bool = False
    #: The source's resolved automatic ceiling when it is not the data type's
    #: maximum (decision 39): Auto also leaves out native values at or above it.
    saturation: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    #: Flat field applied in pyFAI's normalization; unusable pixels are NaN
    #: (see ``prepare_flatfield``), which pyFAI masks.
    flat: np.ndarray | None = field(default=None, repr=False, compare=False)
    #: Dark current pyFAI subtracts before integration; unusable pixels are NaN
    #: (see ``prepare_dark``), which pyFAI masks.
    dark: np.ndarray | None = field(default=None, repr=False, compare=False)
    #: GI-CORRECTIONS-1222: the grazing-incidence correction spec (``GICorrections``), or None. An inactive spec
    #: is normalized to None, so it is exactly no correction science. Beside flat/dark, not in GIMode: the warm
    #: integrator key and GIMode's fields stay unchanged.
    gi_corrections: Any = None

    def __post_init__(self) -> None:
        if self.integration_1d is None and self.integration_2d is None:
            raise ValueError(
                "ReductionPlan must include integration_1d or integration_2d."
            )
        if self.gi_corrections is not None:
            from xrd_tools.corrections.grazing import GICorrections  # noqa: PLC0415
            if not isinstance(self.gi_corrections, GICorrections):
                raise TypeError("ReductionPlan.gi_corrections must be a GICorrections or None")
            if not self.gi_corrections.active:
                self.gi_corrections = None
            elif self.gi is None:
                # never a silent no-op: Standard geometry has no GI correction science
                raise ValueError("GI corrections need grazing-incidence geometry (ReductionPlan.gi)")
        if self.threshold_min is not None or self.threshold_max is not None:
            self.mask_saturation = False
        for name in ("flat", "dark"):
            value = getattr(self, name)
            if value is None:
                continue
            value = np.asarray(value)
            if value.ndim != 2:
                raise ValueError(f"ReductionPlan.{name} must be a 2-D array.")
            # pyFAI's compiled kernels refuse a read-only buffer; copy once here.
            setattr(self, name, value if value.flags.writeable else value.copy())


@dataclass(frozen=True, slots=True)
class _WorkerThumbnailPrep:
    """Transient worker-only thumbnail facts resolved during reduction."""

    resolved_mask: np.ndarray | None
    #: The background the reduction subtracted (``_dark_corrected_background``) and the plan it was
    #: resolved with: the thumbnail takes it rather than computing it again (AUD-7), only while the frame
    #: holds it (the prep is released after the worker's thumbnail).
    background: np.ndarray | None = None
    plan: object = None


_THUMBNAIL_MASK_UNSET = object()
_THUMBNAIL_BACKGROUND_UNSET = object()


@dataclass(slots=True)
class FrameReduction:
    """Reduction products for one frame."""

    frame_index: int
    result_1d: IntegrationResult1D | None = None
    result_2d: IntegrationResult2D | None = None
    mode_1d: str | None = None
    mode_2d: str | None = None
    #: Declared companion 2-D results by mode key (ADR-0003 amendment), computed
    #: from the same conditioned frame as ``result_2d``.  ``None`` on every run
    #: that declares one 2-D mode, so the ordinary path allocates nothing.
    extra_results_2d: Mapping[str, IntegrationResult2D] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    corrected_image: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    thumbnail: np.ndarray | None = field(default=None, repr=False, compare=False)
    _thumbnail_mask_baked: bool = field(default=False, repr=False, compare=False)
    _worker_thumbnail_prep: _WorkerThumbnailPrep | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    write_frame_record: bool = True
    #: The Run's angular support of ``result_1d`` (COVERAGE-SUPPORT-20261013): an
    #: ``AngularSupportProfile`` (available or with its reason), or None when the Run captures none.
    angular_support_1d: Any = field(default=None, repr=False, compare=False)
    #: GI-CORRECTIONS-1222: the frame's correction facts (``GIFrameTerms.record()`` plus each output's applied
    #: state), or None when the Run applies no GI correction.
    gi_corrections: Any = field(default=None, repr=False, compare=False)


def _plan_mode_keys(plan: ReductionPlan | None) -> tuple[str, str]:
    gi = getattr(plan, "gi", None)
    if gi is None:
        return DEFAULT_MODE_KEY, DEFAULT_MODE_KEY
    return (
        str(getattr(getattr(gi, "mode_1d", None), "value", getattr(gi, "mode_1d", None))
            or DEFAULT_MODE_KEY),
        str(getattr(getattr(gi, "mode_2d", None), "value", getattr(gi, "mode_2d", None))
            or DEFAULT_MODE_KEY),
    )


#: 2-D modes that may be computed alongside a primary.  Exit angles is excluded:
#: it is not a q-space map and has no companion use.
_COMPANION_MODES_2D = frozenset({"qip_qoop", "q_chi"})
#: ``plan.extra`` key: the frozen output ranges of each companion 2-D mode, as
#: ``{mode: {range_key: (lo, hi)}}``.  A companion never borrows the primary's
#: ranges -- q/chi limits and qip/qoop limits are different quantities.
COMPANION_RANGES_2D = "companion_ranges_2d"


def companion_modes_2d(plan: ReductionPlan | None) -> tuple[str, ...]:
    """The declared 2-D modes computed ALONGSIDE the plan's primary GI mode.

    ``plan.extra["enabled_modes_2d"]`` is the existing declaration of a run's
    2-D results (it already funds their memory).  The primary is
    ``plan.gi.mode_2d``; any other entry is a companion, integrated directly
    from the same conditioned frame and stored as an extra mode of the record.
    """
    extra = getattr(plan, "extra", None)
    declared = extra.get("enabled_modes_2d") if isinstance(extra, dict) else None
    if not declared or len(declared) < 2:
        return ()
    if getattr(plan, "gi", None) is None or plan.integration_2d is None:
        raise ValueError("companion 2-D modes require a GI plan with a 2-D integration")
    primary = _plan_mode_keys(plan)[1]
    modes = tuple(str(getattr(mode, "value", mode)) for mode in declared)
    if modes[0] != primary or len(set(modes)) != len(modes):
        raise ValueError(
            "enabled_modes_2d must list the primary GI 2-D mode first, without "
            f"repeats; got {modes!r} for primary {primary!r}"
        )
    companions = modes[1:]
    if primary not in _COMPANION_MODES_2D or not set(companions) <= _COMPANION_MODES_2D:
        raise ValueError(
            "companion 2-D modes are limited to qip_qoop and q_chi; "
            f"got {modes!r}"
        )
    return companions


def _companion_plan(plan: ReductionPlan, mode: str) -> ReductionPlan:
    """A single-mode 2-D plan for companion *mode*, with ITS OWN ranges."""
    p2d = plan.integration_2d
    extra_2d = {k: v for k, v in p2d.extra.items() if k not in ("x_range", "y_range")}
    ranges = dict((plan.extra.get(COMPANION_RANGES_2D) or {}).get(mode) or {})
    fields = {"radial_range": None, "azimuth_range": None}
    for key, value in ranges.items():
        if key in fields:
            fields[key] = tuple(map(float, value))
        else:
            extra_2d[key] = tuple(map(float, value))
    unit = "q_A^-1" if mode == GI2DMode.Q_CHI.value else _qip_qoop_unit(p2d.unit)
    extra = {k: v for k, v in plan.extra.items() if k not in ("enabled_modes_2d", COMPANION_RANGES_2D, GI_RANGE_ORIGINS)}
    # its own range origins (an Append's saved grid binds them) are this single-mode plan's "2d", never the primary's
    own = (plan.extra.get(GI_RANGE_ORIGINS) or {}).get(f"2d:{mode}")
    if own:
        extra[GI_RANGE_ORIGINS] = {"2d": dict(own)}
    return replace(
        plan,
        integration_1d=None,
        integration_2d=replace(p2d, unit=unit, extra=extra_2d, **fields),
        gi=replace(plan.gi, mode_2d=mode),
        extra=extra,
    )


@dataclass(slots=True)
class ReductionProgress:
    """Progress event emitted by :func:`run_reduction`."""

    scan_name: str
    stage: str
    frame_index: int | None
    completed: int
    total: int
    message: str = ""


@dataclass(slots=True)
class ReductionResult:
    """Summary returned by :func:`run_reduction`."""

    scan_name: str
    frames: dict[int, FrameReduction]
    n_processed: int
    cancelled: bool = False
    output_path: Path | None = None
    failed: bool = False
    error: str | None = None


class FrameOutcome(str, Enum):
    """Typed per-item compute outcome (H10-C1).  ``COMPLETED`` means the
    reduction produced a typed result; the terminal outcomes are exactly the
    paths that previously disappeared inside the writer loop."""

    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED_BEFORE_COMPLETION = "cancelled_before_completion"


@dataclass(frozen=True, slots=True)
class FrameOutcomeReceipt:
    """One per-item outcome from the streaming writer loop (H10-C1).

    Emitted on the WRITER thread, once per drained item: ``COMPLETED`` fires
    BEFORE the sink write hook (compute success is a distinct fact from a
    successful write — an accounting owner must never infer it from
    accepted-minus-written counts), ``FAILED``/``CANCELLED_BEFORE_COMPLETION``
    fire where the writer loop records-and-continues.  ``replacing`` is True
    for a re-fed index (a replace attempt, not a first completion).

    ``attempt`` is the exact per-label acceptance revision minted by
    ``accept_cb`` for the submission that produced this outcome, so an older
    overlapping attempt can never be mistaken for the latest one.  It is
    ``None`` when no acceptance hook is installed.
    """

    frame_index: int
    outcome: FrameOutcome
    replacing: bool
    produced_1d: bool
    produced_2d: bool
    error: str | None = None
    attempt: int | None = None
    #: Mode keys of the companion 2-D results this completion also produced.
    produced_extra_2d: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WriterBatchItemIdentity:
    """Exact accepted-attempt identity for one settled writer-batch item.

    This is a package-owned authority value, not a public completion event.
    The label and ledger attempt are captured from the exact streaming ticket
    that crossed the sink/write settlement boundary.
    """

    frame_index: int
    ledger_attempt: int

    def __post_init__(self) -> None:
        if type(self.frame_index) is not int:
            raise TypeError("writer batch frame index must be an exact int")
        if type(self.ledger_attempt) is not int or self.ledger_attempt < 1:
            raise TypeError(
                "writer batch ledger attempt must be a positive exact int"
            )


@dataclass(frozen=True, slots=True)
class WriterBatchSettlementReceipt:
    """Ordered exact identities for one fully settled writer batch."""

    items: tuple[WriterBatchItemIdentity, ...]

    def __post_init__(self) -> None:
        if type(self.items) is not tuple or not self.items:
            raise TypeError("writer batch settlement items must be a non-empty tuple")
        if any(type(item) is not WriterBatchItemIdentity for item in self.items):
            raise TypeError(
                "writer batch settlement items must be exact "
                "WriterBatchItemIdentity values"
            )
        labels = tuple(item.frame_index for item in self.items)
        if len(set(labels)) != len(labels):
            raise ValueError("writer batch settlement frame labels must be unique")


class ReductionSink(Protocol):
    """Destination for frame reduction products.

    Required hooks: ``begin`` (once, before the first write), ``write`` (once per
    frame index, on the single writer thread), ``finish`` (once, after the last
    write).  The engine also PROBES these OPTIONAL hooks by ``getattr`` and calls
    them when present — implement only the ones a sink needs:

    * ``replace(frame, reduction)`` — re-fed index (reintegration); falls back to
      ``write`` when absent.
    * ``abort(result)`` — finalize on a failed/cancelled run instead of
      ``finish``.
    * ``worker_process(frame, reduction)`` — per-frame prep run on the POOL
      worker thread (NOT the writer), e.g. a thumbnail; lets expensive per-frame
      work fan out instead of serializing on the writer.  Hooks receive the
      transient float32 ``corrected_image`` by default.  A hook that can build
      its result from the frame may expose the exact boolean capability
      ``worker_process_requires_corrected_image = False`` to skip that copy.
    * ``flush(*, force=False)`` — force pending buffered output to its backing
      store (pause / end-of-run).  The save *cadence* (when to call it) is the
      caller's policy (e.g. xdart's ``FlushPolicy``), not the sink's — see
      ADR-0004 §4.
    """

    def begin(self, scan: Scan, plan: ReductionPlan) -> None: ...
    def write(self, frame: Frame, reduction: FrameReduction) -> None: ...
    def finish(self, result: ReductionResult) -> None: ...


@dataclass(slots=True)
class MemorySink:
    """In-memory sink for notebooks, tests, and xdart display handoff."""

    frames: dict[int, FrameReduction] = field(default_factory=dict)

    @property
    def output_sink_kinds(self) -> frozenset[OutputSinkKind]:
        return frozenset({OutputSinkKind.MEMORY})

    def begin(self, scan: Scan, plan: ReductionPlan) -> None:
        self.frames.clear()

    def write(self, frame: Frame, reduction: FrameReduction) -> frozenset[ResultMode]:
        self.frames[int(frame.index)] = reduction

    def finish(self, result: ReductionResult) -> None:
        return None


def _worker_process_requires_corrected_image(sink: object) -> bool:
    """Conservatively probe the optional worker corrected-image capability."""
    value = getattr(sink, "worker_process_requires_corrected_image", True)
    return value if type(value) is bool else True


@dataclass(frozen=True, slots=True)
class CompositeSink:
    """Fan out reduction products to multiple sinks."""

    sinks: tuple[ReductionSink, ...]
    worker_process: Any = field(default=None, init=False, repr=False)
    worker_process_requires_corrected_image: bool = field(
        default=False,
        init=False,
        repr=False,
    )
    output_receipt_capabilities: frozenset[OutputReceiptCapability] = field(
        default_factory=frozenset, init=False,
    )
    output_sink_kinds: frozenset[OutputSinkKind] = field(
        default_factory=frozenset, init=False,
    )
    writer_batch_size: int = field(default=1, init=False)

    @property
    def output_sink_children(self) -> tuple[object, ...]:
        return self.sinks

    def __post_init__(self) -> None:
        capabilities: set[OutputReceiptCapability] = set()
        kinds: set[OutputSinkKind] = set()
        for sink in self.sinks:
            provided = getattr(sink, "output_receipt_capabilities", frozenset())
            if (isinstance(provided, frozenset)
                    and all(isinstance(item, OutputReceiptCapability)
                            for item in provided)):
                capabilities.update(provided)
            provided_kinds = getattr(sink, "output_sink_kinds", frozenset())
            if (isinstance(provided_kinds, frozenset)
                    and all(isinstance(item, OutputSinkKind)
                            for item in provided_kinds)):
                kinds.update(provided_kinds)
        object.__setattr__(
            self, "output_receipt_capabilities", frozenset(capabilities),
        )
        object.__setattr__(self, "output_sink_kinds", frozenset(kinds))
        sizes = (_sink_writer_batch_size(sink) for sink in self.sinks)
        object.__setattr__(self, "writer_batch_size", max(sizes, default=1))
        workers = tuple(
            (sink, hook) for sink in self.sinks
            if callable(hook := getattr(sink, "worker_process", None))
        )
        if workers:
            def process(frame, reduction):
                for _sink, hook in workers:
                    hook(frame, reduction)
            object.__setattr__(self, "worker_process", process)
            object.__setattr__(
                self,
                "worker_process_requires_corrected_image",
                any(
                    _worker_process_requires_corrected_image(sink)
                    for sink, _hook in workers
                ),
            )

    def begin(self, scan: Scan, plan: ReductionPlan) -> None:
        self._begin(scan, plan, self._p0_order()[1])

    def _begin(self, scan, plan, p0) -> None:
        for sink in self._p0_order()[0] if p0 else self.sinks:
            if type(sink) is CompositeSink:
                sink._begin(scan, plan, p0)
            else:
                sink.begin(scan, plan)

    def bind_session(self, facade: Any) -> None:
        for sink in self.sinks:
            bind = getattr(sink, "bind_session", None)
            if callable(bind):
                bind(facade)

    @property
    def recorded_angular_support(self) -> str | None:
        """The children's one recorded coverage choice (an output sink's), or None; two different ones refuse."""
        recorded = {value for value in (getattr(sink, "recorded_angular_support", None) for sink in self.sinks)
                    if value is not None}
        if len(recorded) > 1:
            raise ValueError("the Run's output sinks recorded different angular coverage choices")
        return next(iter(recorded), None)

    def bind_angular_support(self, enabled: bool) -> None:
        for sink in self.sinks:
            bind = getattr(sink, "bind_angular_support", None)
            if callable(bind):
                bind(enabled)

    def write(self, frame: Frame, reduction: FrameReduction) -> None:
        for sink in self.sinks:
            sink.write(frame, reduction)

    def write_batch(self, items: Iterable[tuple[Frame, FrameReduction]]) -> None:
        batch = tuple(items)
        for sink in self.sinks:
            _emit_sink_write_batch(sink, batch)

    def replace(self, frame: Frame, reduction: FrameReduction) -> None:
        for sink in self.sinks:
            _emit_sink_replace(sink, frame, reduction)

    @staticmethod
    def _p0_nexus_count(sink):
        kind = type(sink)
        if kind is not CompositeSink:
            return (
                0 if kind in {MemorySink, TransactionalXYESink}
                else 1 if kind is NexusSink else None
            )
        counts = tuple(map(CompositeSink._p0_nexus_count, sink.sinks))
        return None if None in counts else sum(counts)

    def _p0_order(self):
        counts = tuple(map(self._p0_nexus_count, self.sinks))
        if type(self) is not CompositeSink or None in counts or sum(counts) != 1:
            return self.sinks, False
        owner = counts.index(1)
        return (self.sinks[owner], *self.sinks[:owner], *self.sinks[owner + 1:]), True

    def _terminal(self, result, *, failed, p0) -> NexusTerminalResult | None:
        values, error = [], None
        sinks, nexus_first = self._p0_order() if p0 else (self.sinks, False)
        for position, sink in enumerate(sinks):
            hook = getattr(sink, "abort", None) if failed else sink.finish
            try:
                value = (sink._terminal(result, failed=failed, p0=p0)
                         if type(sink) is CompositeSink else
                         (hook if callable(hook) else sink.finish)(result))
            except BaseException as exc:  # pragma: no cover - defensive fan-out
                if nexus_first and position == 0:
                    raise
                error = exc if error is None else error
            else:
                if nexus_first and position == 0 and type(value) is not NexusTerminalResult:
                    raise RuntimeError("CompositeSink Nexus branch did not settle")
                values.append(value)
        if error is not None:
            raise error
        terminals = [value for value in values if type(value) is NexusTerminalResult]
        if len(terminals) > 1:
            raise RuntimeError("CompositeSink terminal requires exactly one Nexus owner")
        return terminals[0] if terminals else None

    def finish(self, result: ReductionResult) -> NexusTerminalResult | None:
        return self._terminal(result, failed=False, p0=self._p0_order()[1])

    def abort(self, result: ReductionResult | None) -> NexusTerminalResult | None:
        return self._terminal(result, failed=True, p0=self._p0_order()[1])

    def flush(self, *, force: bool = False) -> None:
        for sink in self.sinks:
            flush = getattr(sink, "flush", None)
            if callable(flush):
                flush(force=force)

    def _settle_deferred_publication_drops(
        self, frame: Frame, reduction: FrameReduction,
    ) -> None:
        for sink in self.sinks:
            settle = getattr(sink, "_settle_deferred_publication_drops", None)
            if callable(settle):
                settle(frame, reduction)

    def perf_snapshot(self) -> dict[str, float]:
        values: dict[str, float] = {}
        for sink in self.sinks:
            snapshot = getattr(sink, "perf_snapshot", None)
            if callable(snapshot):
                for key, elapsed in snapshot().items():
                    values[key] = values.get(key, 0.0) + float(elapsed)
        return values


def _emit_sink_replace(
    sink: ReductionSink, frame: Frame, reduction: FrameReduction
) -> None:
    """Re-emit an already-written frame as a *replace*.

    Used when a session is fed an index it has already processed (reintegrate /
    replace re-feed).  Sinks that distinguish replace from first-write expose a
    ``replace`` hook; the rest fall back to ``write`` because their ``write`` is
    already idempotent per frame index (MemorySink/XYESink overwrite by index,
    NexusSink upserts the frame slot).
    """

    replace = getattr(sink, "replace", None)
    if callable(replace):
        replace(frame, reduction)
    else:
        sink.write(frame, reduction)


def _sink_writer_batch_size(sink: object) -> int:
    value = getattr(sink, "writer_batch_size", 1)
    if type(value) is not int or value < 1:
        raise TypeError("sink writer_batch_size must be a positive exact int")
    return value


def _emit_sink_write_batch(sink: ReductionSink, items: tuple[tuple, ...]) -> None:
    write_batch = getattr(sink, "write_batch", None)
    if callable(write_batch):
        write_batch(items)
        return
    for frame, reduction in items:
        sink.write(frame, reduction)


_XYE_WRITE_END = object()


def _performance_timing_enabled() -> bool:
    return (
        bool(os.environ.get("XDART_PERF"))
        or os.environ.get("XDART_PERF_QUARTILES", "").strip() == "1"
    )


@dataclass(slots=True)
class XYESink:
    """Write 1D reductions as one ``.xye`` file per frame."""

    directory: Path | str
    pattern: str = "{scan}_{frame:04d}.xye"
    _scan_name: str = field(default="", init=False, repr=False)
    _perf_enabled: bool = field(default=False, init=False, repr=False)
    _perf_write: float = field(default=0.0, init=False, repr=False)
    _perf_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False,
    )
    _pending: Any = field(default=None, init=False, repr=False)
    _worker: Any = field(default=None, init=False, repr=False)
    _errors: list[BaseException] = field(default_factory=list, init=False, repr=False)

    @property
    def output_sink_kinds(self) -> frozenset[OutputSinkKind]:
        return frozenset({OutputSinkKind.XYE})

    def __post_init__(self) -> None:
        if not isinstance(self.directory, Path):
            self.directory = Path(self.directory)
        self._perf_enabled = _performance_timing_enabled()

    def begin(self, scan: Scan, plan: ReductionPlan) -> None:
        self._scan_name = scan.name
        with self._perf_lock:
            self._perf_write = 0.0
        self._errors.clear()
        self.directory.mkdir(parents=True, exist_ok=True)
        pending: queue.Queue[object] = queue.Queue(maxsize=16)
        self._pending = pending

        def write_pending() -> None:
            while True:
                item = pending.get()
                try:
                    if item is _XYE_WRITE_END:
                        return
                    path, radial, intensity, sigma = item
                    started = time.perf_counter() if self._perf_enabled else 0.0
                    try:
                        write_xye(path, radial, intensity, sigma)
                    except BaseException as error:
                        self._errors.append(error)
                    finally:
                        if self._perf_enabled:
                            with self._perf_lock:
                                self._perf_write += (
                                    time.perf_counter() - started
                                )
                finally:
                    pending.task_done()

        self._worker = threading.Thread(
            target=write_pending,
            name="xrd-tools-xye-writer",
            daemon=True,
        )
        self._worker.start()

    def write(self, frame: Frame, reduction: FrameReduction) -> None:
        result = reduction.result_1d
        if result is None:
            return
        path = self.directory / self.pattern.format(
            scan=self._scan_name,
            frame=int(frame.index),
            label=frame.label,
        )
        pending = self._pending
        if pending is None:
            raise RuntimeError("XYESink.write called before begin().")
        pending.put((path, result.radial, result.intensity, result.sigma))

    def finish(self, result: ReductionResult) -> None:
        pending, worker = self._pending, self._worker
        if pending is not None and worker is not None:
            pending.put(_XYE_WRITE_END)
            worker.join()
        self._pending = None
        self._worker = None
        if self._errors:
            error = self._errors[0]
            self._errors.clear()
            raise error

    def abort(self, result: ReductionResult) -> None:
        self.finish(result)

    def perf_snapshot(self) -> dict[str, float]:
        with self._perf_lock:
            return {"sink_xye_write": self._perf_write}


@dataclass(frozen=True, slots=True)
class _TransactionalXYEHandoff:
    identity: tuple[int, XyeSnapshot]
    descriptors: tuple[tuple[int, ResultMode, str], ...]
    kind: str


@dataclass(slots=True)
class TransactionalXYESink:
    """Publish dynamic 1-D values through the shared H23 transaction owner."""

    directory: Path | str
    stale_paths: tuple[Path | str, ...] = field(default=(), kw_only=True)
    pattern: str = field(default="{scan}_{frame:04d}.xye", kw_only=True)
    prefix: str | None = field(default=None, kw_only=True)
    output_family: str | None = field(default=None, kw_only=True)
    _run_owner: OwnerToken = field(init=False, repr=False)
    _transaction: Any = field(init=False, repr=False)
    _canonical_directory: Path = field(init=False, repr=False)
    _stale_paths: tuple[Path | str, ...] = field(init=False, repr=False)
    _pattern: str = field(init=False, repr=False)
    _canonical_target: str = field(init=False, repr=False)
    _boundary: Any = field(default=None, init=False, repr=False)
    _scan_name: str = field(default="", init=False, repr=False)
    _mode: ResultMode | None = field(default=None, init=False, repr=False)
    _transition_kind: str | None = field(default=None, init=False, repr=False)
    _handoff: _TransactionalXYEHandoff | None = field(
        default=None, init=False, repr=False,
    )
    _transition_ordinal: int = field(default=0, init=False, repr=False)
    _published_any: bool = field(default=False, init=False, repr=False)
    _stage_nonce: str = field(init=False, repr=False)
    _stage_paths: dict[int, Path] = field(default_factory=dict, init=False, repr=False)
    _ready_labels: set[int] = field(default_factory=set, init=False, repr=False)
    _pending: Any = field(default=None, init=False, repr=False)
    _worker: Any = field(default=None, init=False, repr=False)
    _errors: list[BaseException] = field(default_factory=list, init=False, repr=False)
    _perf_enabled: bool = field(default=False, init=False, repr=False)
    _perf_values: dict[str, float] = field(
        default_factory=dict, init=False, repr=False,
    )
    _perf_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False,
    )

    def __post_init__(self) -> None:
        if self.output_family is not None and not is_artifact_family(self.output_family):
            raise ValueError("transactional XYE output family is invalid")
        if self.pattern != "{scan}_{frame:04d}.xye":
            raise ValueError(
                "transactional XYE supports only the direct per-frame pattern"
            )
        if self.prefix is not None:
            if type(self.prefix) is not str or self.prefix not in {
                "iq", "itth", "iqip", "iqoop", "iexit",
            }:
                raise ValueError("transactional XYE prefix is invalid")
            self.pattern = f"{self.prefix}_{{scan}}_{{frame:04d}}.xye"
        self.stale_paths = tuple(self.stale_paths)
        self._stale_paths = self.stale_paths
        self._pattern = self.pattern
        owner = OwnerToken(f"transactional-xye:{self.directory}")
        transaction = get_output_transaction_coordinator().prepare_xye(
            self.directory, run_owner=owner,
        )
        normalized = transaction.snapshot().directory
        self.directory = Path(normalized)
        self._canonical_directory = self.directory
        self._run_owner = owner
        self._transaction = transaction
        self._canonical_target = f"xye:{normalized}"
        self._stage_nonce = uuid4().hex
        self._perf_enabled = _performance_timing_enabled()

    @property
    def output_sink_kinds(self) -> frozenset[OutputSinkKind]:
        return frozenset({OutputSinkKind.XYE})

    @property
    def output_receipt_capabilities(self) -> frozenset[OutputReceiptCapability]:
        return frozenset({OutputReceiptCapability.DURABLE_XYE})

    @property
    def canonical_target(self) -> str:
        return self._canonical_target

    @property
    def _settlement_pending(self) -> bool:
        return self._transition_kind is not None

    @property
    def _has_canonical_output(self) -> bool:
        return self._published_any

    def bind_session(self, boundary: Any) -> None:
        if getattr(boundary, "defer_epoch_durability", None) is not True:
            raise TypeError(
                "transactional XYE requires the deferred dynamic writer boundary"
            )
        if self._boundary is not None and self._boundary is not boundary:
            raise RuntimeError("transactional XYE boundary identity changed")
        self._boundary = boundary

    def begin(self, scan: Scan, plan: ReductionPlan) -> None:
        boundary = self._boundary
        if boundary is None:
            raise RuntimeError("transactional XYE has no bound writer boundary")
        if plan.integration_1d is None:
            raise ValueError("transactional XYE requires one 1-D result mode")
        mode_1d, mode_2d = _plan_mode_keys(plan)
        mode = ResultMode.one_d(mode_1d)
        if self._canonical_target not in boundary.targets_for(mode):
            raise ValueError("transactional XYE target does not match the 1-D mode")
        if (
            plan.integration_2d is not None
            and self._canonical_target in boundary.targets_for(
                ResultMode.two_d(mode_2d)
            )
        ):
            raise ValueError("transactional XYE target cannot satisfy a 2-D mode")
        self._scan_name = self.output_family if self.output_family is not None else scan.name
        self._mode = mode
        self._errors.clear()
        with self._perf_lock:
            self._perf_values = {
                "sink_xye_write": 0.0,
                "sink_xye_worker_format": 0.0,
                "sink_xye_enqueue_wait": 0.0,
                "sink_xye_queue_high_water": 0,
                "sink_xye_drain": 0.0,
                "sink_xye_promotion": 0.0,
                "sink_xye_generated": 0,
            }
        self._canonical_directory.mkdir(parents=True, exist_ok=True)
        pending: queue.Queue[object] = queue.Queue(maxsize=16)
        self._pending = pending

        def write_pending() -> None:
            while True:
                item = pending.get()
                try:
                    if item is _XYE_WRITE_END:
                        return
                    label, radial, intensity, sigma = item
                    try:
                        self._format_stage(
                            label, radial, intensity, sigma, worker=True,
                        )
                    except BaseException as error:
                        self._errors.append(error)
                finally:
                    pending.task_done()

        self._worker = threading.Thread(
            target=write_pending,
            name="xrd-tools-xye-writer",
            daemon=True,
        )
        self._worker.start()

    def _path_for(self, frame: Frame) -> Path:
        path = os.path.normcase(os.path.abspath(str(
            self._canonical_directory / self._pattern.format(
                scan=self._scan_name,
                frame=int(frame.index),
                label=frame.label,
            )
        )))
        if os.path.dirname(path) != str(self._canonical_directory):
            raise ValueError(
                "transactional XYE output path must stay in its canonical directory"
            )
        return Path(path)

    def _stage_path(self, label: int) -> Path:
        return self._canonical_directory / (
            f".xdart-xye-{self._stage_nonce}-{int(label)}.tmp"
        )

    def _format_stage(
        self, label: int, radial, intensity, sigma, *, worker: bool,
    ) -> None:
        label = int(label)
        stage = self._stage_path(label)
        self._stage_paths[label] = stage
        self._ready_labels.discard(label)
        started = time.perf_counter() if self._perf_enabled else 0.0
        try:
            write_xye(stage, radial, intensity, sigma)
        finally:
            if self._perf_enabled and worker:
                elapsed = max(0.0, time.perf_counter() - started)
                with self._perf_lock:
                    self._perf_values["sink_xye_worker_format"] += elapsed
                    self._perf_values["sink_xye_write"] += elapsed
        self._ready_labels.add(label)
        if self._perf_enabled:
            with self._perf_lock:
                self._perf_values["sink_xye_generated"] += 1

    def _drain_worker(self, *, terminal: bool) -> None:
        pending, worker = self._pending, self._worker
        started = time.perf_counter() if self._perf_enabled else 0.0
        if pending is not None and worker is not None:
            if terminal:
                pending.put(_XYE_WRITE_END)
                worker.join()
                self._pending = None
                self._worker = None
            else:
                pending.join()
        if self._perf_enabled:
            with self._perf_lock:
                self._perf_values["sink_xye_drain"] += max(
                    0.0, time.perf_counter() - started,
                )

    def _cleanup_staging(self) -> None:
        failures: list[BaseException] = []
        for label, path in tuple(self._stage_paths.items()):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except BaseException as error:
                failures.append(error)
                continue
            self._stage_paths.pop(label, None)
            self._ready_labels.discard(label)
        if failures:
            raise failures[0]

    def write(self, frame: Frame, reduction: FrameReduction) -> None:
        result = reduction.result_1d
        if result is None:
            return
        mode = ResultMode.one_d(
            str(reduction.mode_1d or DEFAULT_MODE_KEY)
        )
        if self._mode is None:
            raise RuntimeError("TransactionalXYESink.write called before begin().")
        if mode != self._mode:
            raise ValueError("transactional XYE result mode changed during the run")
        pending = self._pending
        if pending is None:
            raise RuntimeError("TransactionalXYESink worker is not active")
        label = int(frame.index)
        path = self._path_for(frame)
        self._transaction.stage(
            self._run_owner,
            label,
            (path, mode, result.radial, result.intensity, result.sigma),
        )
        self._stage_paths[label] = self._stage_path(label)
        started = time.perf_counter() if self._perf_enabled else 0.0
        pending.put((
            label, result.radial, result.intensity, result.sigma,
        ))
        if self._perf_enabled:
            with self._perf_lock:
                self._perf_values["sink_xye_enqueue_wait"] += max(
                    0.0, time.perf_counter() - started,
                )
                self._perf_values["sink_xye_queue_high_water"] = max(
                    self._perf_values["sink_xye_queue_high_water"],
                    pending.qsize(),
                )

    def replace(self, frame: Frame, reduction: FrameReduction) -> None:
        self.write(frame, reduction)

    def flush(self, *, force: bool = False) -> None:
        return None

    def finish(self, result: ReductionResult) -> None:
        return None

    def abort(self, result: ReductionResult | None) -> None:
        if self._settlement_pending:
            raise RuntimeError("attempted XYE publication requires exact retry")
        self._drain_worker(terminal=True)
        self._transaction.abandon(run_owner=self._run_owner)
        self._cleanup_staging()
        if self._errors:
            error = self._errors[0]
            self._errors.clear()
            raise error

    def _publish_values(self, values) -> tuple[tuple[int, ResultMode, str], ...]:
        if self._errors:
            error = self._errors[0]
            self._errors.clear()
            raise error
        descriptors = []
        started = time.perf_counter() if self._perf_enabled else 0.0
        for label, value in values:
            path, mode, radial, intensity, sigma = value
            label = int(label)
            stage = self._stage_path(label)
            if label not in self._ready_labels or not stage.exists():
                self._format_stage(
                    label, radial, intensity, sigma, worker=False,
                )
            os.replace(stage, path)
            self._stage_paths.pop(label, None)
            self._ready_labels.discard(label)
            descriptors.append((int(label), mode, self._canonical_target))
        if self._perf_enabled:
            with self._perf_lock:
                self._perf_values["sink_xye_promotion"] += max(
                    0.0, time.perf_counter() - started,
                )
        return tuple(descriptors)

    def _settle_transition(self, kind: str, boundary: Any):
        if kind not in {"epoch", "finish"}:
            raise ValueError("unknown transactional XYE transition")
        if boundary is not self._boundary:
            raise RuntimeError("transactional XYE settlement changed boundary")
        if self._transition_kind not in {None, kind}:
            raise RuntimeError("another XYE transition remains unsettled")
        self._transition_kind = kind
        handoff = self._handoff
        if handoff is None:
            published: list[tuple[int, ResultMode, str]] = []

            def publisher(values) -> None:
                published.extend(self._publish_values(values))

            try:
                self._drain_worker(terminal=kind == "finish")
                snapshot = self._transaction.snapshot()
                if snapshot.retryable:
                    token = snapshot.cleanup_token
                    if token is None:
                        raise RuntimeError("retryable XYE transaction lost its token")
                    snapshot = self._transaction.retry_publication(
                        token, publisher=publisher,
                    )
                elif kind == "epoch":
                    snapshot = self._transaction.publish_epoch(
                        run_owner=self._run_owner,
                        stale_paths=self._stale_paths,
                        publisher=publisher,
                    )
                else:
                    snapshot = self._transaction.publish(
                        run_owner=self._run_owner,
                        stale_paths=self._stale_paths,
                        publisher=publisher,
                    )
            except BaseException:
                if not self._transaction.snapshot().retryable:
                    self._transition_kind = None
                raise
            self._transition_ordinal += 1
            handoff = _TransactionalXYEHandoff(
                (self._transition_ordinal, snapshot), tuple(published), kind,
            )
            self._handoff = handoff
            self._published_any = self._published_any or bool(published)
        receipts = tuple(
            boundary.capture_receipt(label, mode, target)
            for label, mode, target in handoff.descriptors
        )
        boundary.commit_durable(receipts)
        return handoff.identity

    def perf_snapshot(self) -> dict[str, float]:
        with self._perf_lock:
            return dict(self._perf_values)

    def _acknowledge_transition(self, identity) -> None:
        handoff = self._handoff
        if handoff is None or identity is not handoff.identity:
            raise RuntimeError("transactional XYE promotion identity changed")
        self._handoff = None
        self._transition_kind = None


# One admission policy is owned by each alternative constructor, so a caller
# may never smuggle it in through **sink_values.  Kept as one constant because
# three hand-maintained copies already let "create_new" through two of them.
_ADMISSION_OWNED_KWARGS = (
    "append_preflight",
    "same_run_intent",
    "allow_unbound_same_run",
    "create_new",
)


@dataclass(slots=True)
class NexusSink:
    """Headless value adapter for :class:`NexusRecordWriter`.

    The shared writer owns the open handle, row cursors, H10 durability
    receipts, flush cadence, partial-file preservation, and terminal state.
    This adapter only converts reduction-domain values into ``RecordWrite`` and
    ``WriterFinalization`` objects.  ``file_lock`` is optional and borrowed;
    without one this retains the pre-cutover single-session serialization
    contract rather than claiming cross-session exclusion.  H23-C3 supplies
    the canonical GUI lock at its composition boundary.
    """

    worker_process_requires_corrected_image = False

    path: Path | str
    entry: str = "entry"
    # Default honors XDART_INTEGRATED_COMPRESSION (gzip when unset) so a headless
    # run picks up the same override as the GUI; pass compression= to bypass.
    compression: str | None = field(default_factory=resolve_stack_compression)
    overwrite: bool = False
    flush_every: int | None = 16
    atomic: bool | None = None
    complete_record: bool = True
    source_base: Path | str | None = None
    #: ROOT FAMILY persisted on the entry so a LATER operation consumes it
    #: instead of deriving one from this artifact's own stem.  Without it,
    #: reintegrating `sample_int2d.nexus` yields the chained
    #: `sample_int2d_reintegrate1d.nexus` that ADR-0010 forbids by name.
    artifact_family: str | None = None
    write_thumbnails: bool = True
    thumbnail_max: int = 256
    run_configuration_provenance: Mapping[str, Any] | None = field(
        default=None, repr=False,
    )
    source_execution_provenance: Mapping[str, Any] | None = field(
        default=None, repr=False,
    )
    source_snapshots_provenance: Mapping[str, Mapping[str, Any]] | None = None
    file_lock: Any | None = None
    append_preflight: AppendPreflight | None = None
    same_run_intent: AppendIntent | None = None
    allow_unbound_same_run: bool = False
    incremental_finalization: bool = False
    durable_fsync: bool = True
    rollback_until_commit: bool = False
    create_new: bool = False
    #: An automatic replacement's output as its Append classification read it (size, mtime_ns, ctime_ns, device,
    #: inode): the transaction admits only that file, so one substituted since is never overwritten (Codex
    #: N-d3ec12d9 R1). Compared as the admission snapshot compares, without ctime.
    replacement_target_state: tuple[int, int, int, int, int] | None = None
    _writer: NexusRecordWriter | None = field(default=None, init=False, repr=False)
    _transaction: Any | None = field(default=None, init=False, repr=False)
    _lease: Any | None = field(default=None, init=False, repr=False)
    _attempt: Any | None = field(default=None, init=False, repr=False)
    _transaction_owners: tuple[Any, Any, dict] | None = field(
        default=None, init=False, repr=False,
    )
    _scan: "Scan | None" = field(default=None, init=False, repr=False)
    _plan: "ReductionPlan | None" = field(default=None, init=False, repr=False)
    _session_facade: Any | None = field(default=None, init=False, repr=False)
    _primary_mode_1d: str = field(default=DEFAULT_MODE_KEY, init=False, repr=False)
    _primary_mode_2d: str = field(default=DEFAULT_MODE_KEY, init=False, repr=False)
    #: GI-CORRECTIONS-1222: the Run's GI record header (``gi_record_header``), or None without GI correction science
    _gi_record_header: Any | None = field(default=None, init=False, repr=False)
    _extension_owner: Any | None = field(default=None, init=False, repr=False)
    _pending_append_decision: Any | None = field(default=None, init=False, repr=False)
    #: the Run's bound “Record angular coverage” choice, applied to every writer this sink opens
    _angular_support_enabled: bool | None = field(default=None, init=False, repr=False)
    _epoch_decision: Any | None = field(default=None, init=False, repr=False)
    _source_snapshots: dict[str, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _run_configuration: dict[str, Any] | None = field(
        default=None, init=False, repr=False,
    )
    _fast_regenerable: bool = field(default=False, init=False, repr=False)
    _in_place_append: bool = field(default=False, init=False, repr=False)
    _source_execution: dict[str, Any] | None = field(
        default=None, init=False, repr=False,
    )
    _terminal_result: NexusTerminalResult | None = field(
        default=None, init=False, repr=False,
    )
    _deferred_publication_drops: dict[int, tuple[ResultMode, ...]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _defer_publication_drop_settlement: bool = field(
        default=False, init=False, repr=False,
    )
    _writer_batch_size: int = field(default=1, init=False, repr=False)
    _nexus_record_batch_size: int | None = field(default=None, init=False, repr=False)
    _pending_record_writes: list[tuple[RecordWrite, tuple[ResultMode, ...], int]] = field(
        default_factory=list, init=False, repr=False,
    )
    _settled_buffered_drop_labels: set[int] = field(
        default_factory=set, init=False, repr=False,
    )
    #: Companion 2-D mode writes awaiting their frame's primary write, by label.
    #: The writer takes one record per label per batch and accepts a sibling
    #: mode as a later write for the same frame, so they follow the primary.
    _companion_record_writes: dict[int, tuple[RecordWrite, ...]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _existing_append_intent: AppendIntent | None = field(
        default=None, init=False, repr=False,
    )
    _existing_append_prefix: AppendCommittedPrefix | None = field(
        default=None, init=False, repr=False,
    )
    _existing_append_pending: bool = field(default=False, init=False, repr=False)
    _replacement: tuple[Any, ...] | None = field(default=None, init=False, repr=False)
    _finite_candidate: tuple[Any, ...] | None = field(
        default=None, init=False, repr=False,
    )
    _perf_nexus_write: float = field(default=0.0, init=False, repr=False)
    _perf_nexus_flush: float = field(default=0.0, init=False, repr=False)
    _perf_nexus_enabled: bool = field(default=False, init=False, repr=False)
    _perf_nexus_lock: Any = field(
        default_factory=threading.Lock, init=False, repr=False,
    )

    @classmethod
    def for_existing_append(
        cls,
        path: Path | str,
        intent: AppendIntent,
        *,
        committed_prefix: AppendCommittedPrefix | None = None,
        **sink_values: Any,
    ) -> "NexusSink":
        """Build a sink that qualifies one existing target lazily at begin."""
        if type(intent) is not AppendIntent:
            raise TypeError("existing Append requires an exact AppendIntent")
        if (committed_prefix is not None
                and type(committed_prefix) is not AppendCommittedPrefix):
            raise TypeError(
                "existing Append prefix must be an exact AppendCommittedPrefix"
            )
        if any(name in sink_values for name in _ADMISSION_OWNED_KWARGS):
            raise ValueError("existing Append owns its admission policy")
        sink = cls(path, **sink_values)
        if sink.overwrite:
            raise ValueError("existing Append cannot overwrite its target")
        sink._existing_append_intent = intent
        sink._existing_append_prefix = committed_prefix
        sink._existing_append_pending = True
        return sink

    @classmethod
    def for_existing_replacement(
        cls, path: Path | str, *, expected_target_snapshot: TargetSnapshot,
        dimension: str, labels: tuple[int, ...], audit_bytes: bytes,
        selected_plan: Mapping[str, Any], selected_gi_mode: str | None,
        source_execution: Mapping[str, Any], append_lineage: bytes | None,
        cancel_token: threading.Event | None = None, **sink_values: Any,
    ) -> "NexusSink":
        """Bind one selected-dimension rewrite to an admitted existing target."""
        if type(expected_target_snapshot) is not TargetSnapshot or type(source_execution) is not dict or append_lineage is not None and type(append_lineage) is not bytes or cancel_token is not None and type(cancel_token) is not threading.Event: raise TypeError("replacement requires exact target/source/cancellation objects")
        if any(name in sink_values
               for name in ("overwrite",) + _ADMISSION_OWNED_KWARGS):
            raise ValueError("existing replacement owns its output policy")
        sink = cls(path, overwrite=False, **sink_values)
        sink._replacement = (
            expected_target_snapshot, dimension, tuple(labels), bytes(audit_bytes), dict(selected_plan), selected_gi_mode, cancel_token, dict(source_execution), append_lineage,
        )
        return sink

    @classmethod
    def for_finite_replacement(
        cls,
        path: Path | str,
        document: h5py.File,
        request: FiniteArtifactRequest,
        seed_binding: FiniteSeedBinding,
        candidate_binding: FiniteCandidateBinding,
        prepared_manifest_admission: PreparedManifestAdmission | None = None,
        *,
        dimension: str,
        labels: tuple[int, ...],
        audit_bytes: bytes,
        selected_plan: Mapping[str, Any],
        selected_gi_mode: str | None,
        source_execution: Mapping[str, Any],
        append_lineage: bytes | None,
        cancel_token: threading.Event | None = None,
        **sink_values: Any,
    ) -> "NexusSink":
        """Bind selected replacement to one publisher-owned private document."""

        if (
            type(document) is not h5py.File
            or not document.id.valid
            or document.mode != "r+"
            or type(request) is not FiniteArtifactRequest
            or type(seed_binding) is not FiniteSeedBinding
            or type(candidate_binding) is not FiniteCandidateBinding
            or seed_binding.request is not request
            or not seed_binding.authorizes(candidate_binding)
            or prepared_manifest_admission is not None
            and type(prepared_manifest_admission) is not PreparedManifestAdmission
            or dimension not in {"1d", "2d"}
            or request.output_artifact != str(Path(path))
            or request.operation_kind != f"reintegrate-{dimension}"
            or type(source_execution) is not dict
            or append_lineage is not None
            and type(append_lineage) is not bytes
            or cancel_token is not None
            and type(cancel_token) is not threading.Event
        ):
            raise TypeError(
                "finite replacement requires exact document/request/source objects"
            )
        if any(
            name in sink_values
            for name in ("overwrite", "atomic") + _ADMISSION_OWNED_KWARGS
        ):
            raise ValueError("finite replacement owns its output policy")
        sink = cls(path, overwrite=False, atomic=False, **sink_values)
        sink._replacement = (
            None,
            dimension,
            tuple(labels),
            bytes(audit_bytes),
            dict(selected_plan),
            selected_gi_mode,
            cancel_token,
            dict(source_execution),
            append_lineage,
        )
        sink._finite_candidate = (
            document,
            request,
            seed_binding,
            candidate_binding,
            prepared_manifest_admission,
        )
        return sink

    @classmethod
    def for_finite_document(
        cls,
        path: Path | str,
        document: h5py.File,
        *,
        entry: str = "entry",
        lineage_intent: AppendIntent | None = None,
        **sink_values: Any,
    ) -> "NexusSink":
        """Bind a cold fresh document owned by finite publication.

        This is intentionally not a transaction or a per-frame mode: the
        caller owns one already-open private document and publishes it only
        after the writer has detached and that owner has actually closed it.
        """
        if (
            not isinstance(document, h5py.File)
            or not document.id.valid
            or document.mode != "r+"
            or any(name in sink_values for name in ("overwrite", "atomic") + _ADMISSION_OWNED_KWARGS)
        ):
            raise TypeError("finite document requires one owned fresh h5py.File")
        sink = cls(
            path, entry=entry, overwrite=False, atomic=False,
            same_run_intent=lineage_intent, **sink_values,
        )
        sink._finite_candidate = (document, None, None, None, None)
        return sink

    @property
    def output_sink_kinds(self) -> frozenset[OutputSinkKind]:
        return frozenset({OutputSinkKind.NEXUS})

    @property
    def writer_batch_size(self) -> int:
        return self._writer_batch_size

    @property
    def finalization_started(self) -> bool:
        """Whether the current epoch has entered its writer finish steps."""
        return (
            self._pending_append_decision is None
            and self._writer is not None
            and self._writer.finalization_started
        )

    @property
    def integrity_hold_retryable(self) -> bool:
        """Whether the current writer owns a recoverable close rather than a refused checkpoint/terminal seal."""
        return self.finalization_started and self._writer.integrity_hold_retryable

    def _configure_writer_batch_size(self, value: int) -> None:
        if type(value) is not int or not 1 <= value <= 16:
            raise TypeError("Nexus writer batch size must be an exact int in [1, 16]")
        if self._writer is not None:
            raise RuntimeError("Nexus writer batch size must bind before begin")
        self._writer_batch_size = value

    @property
    def nexus_record_batch_size(self) -> int | None:
        return self._nexus_record_batch_size

    def _configure_nexus_record_batch_size(self, value: int) -> None:
        if type(value) is not int or not 1 <= value <= 16:
            raise TypeError("Nexus record batch size must be an exact int in [1, 16]")
        if self._writer is not None:
            raise RuntimeError("Nexus record batch size must bind before begin")
        self._nexus_record_batch_size = value

    def __post_init__(self) -> None:
        self.path = require_current_output_path(self.path)
        if type(self.durable_fsync) is not bool:
            raise TypeError("Nexus durable_fsync must be an exact bool")
        if type(self.rollback_until_commit) is not bool:
            raise TypeError("Nexus rollback_until_commit must be an exact bool")
        if type(self.create_new) is not bool:
            raise TypeError("Nexus create_new must be an exact bool")
        if self.create_new and self.append_preflight is not None:
            raise ValueError("create-new output cannot consume an Append preflight")
        if (self.append_preflight is not None
                and self.durable_fsync != self.append_preflight._transaction.durable_fsync):
            raise ValueError(
                "Append fsync policy differs from its admitted preflight"
            )
        if self.overwrite and self.append_preflight is not None:
            raise ValueError("Overwrite cannot consume an Append preflight")
        if (self.rollback_until_commit and self.append_preflight is not None
                and self.append_preflight._transaction.in_place):
            raise ValueError("an explicit full-rollback sink cannot write its Append in place")
        if self.same_run_intent is not None and self.append_preflight is not None:
            raise ValueError("same-run creation and cross-run Append are distinct policies")
        if self.allow_unbound_same_run and (
            not self.overwrite
            or self.append_preflight is not None
            or self.same_run_intent is not None
        ):
            raise ValueError(
                "unbound same-run adoption requires a fresh Overwrite owner"
            )
        from xrd_tools.reduction.provenance_config import jsonable_run_value

        if self.run_configuration_provenance is not None:
            self._run_configuration = jsonable_run_value(
                self.run_configuration_provenance,
                path="run_configuration",
            )
        config = self._run_configuration or {}
        # An Append's output replaced whole (its images changed on disk) is as regenerable as an Overwrite's.
        replacement = config.get("append_replacement")
        replaced = isinstance(replacement, Mapping) and replacement.get("effective_output_mode") == "Overwrite"
        self._fast_regenerable = bool(
            self.overwrite and (config.get("output_mode") == "Overwrite" or replaced)
            and config.get("live_mode") is False and not self.rollback_until_commit)
        # A finite Append writes its existing output in place (maintainer,
        # 2026-10-23); an explicit full-rollback request keeps the preserved copy.
        self._in_place_append = bool(
            not self.overwrite and config.get("live_mode") is False
            and not self.rollback_until_commit)
        if self.source_execution_provenance is not None:
            self._source_execution = jsonable_run_value(
                self.source_execution_provenance,
                path="source_execution",
            )
        self.run_configuration_provenance = None
        self.source_execution_provenance = None
        snapshots = self.source_snapshots_provenance or {}
        self._source_snapshots = {
            str(path): jsonable_run_value(snapshot, path=f"source_snapshot[{path!r}]")
            for path, snapshot in snapshots.items()
        }
        self.source_snapshots_provenance = None

    @property
    def _tmp_path(self) -> Path | None:
        writer = self._writer
        if writer is None or writer.phase.value not in {"active", "partial"}:
            return None
        active = writer.active_path
        return active if active is not None and active != self.path else None

    def bind_session(self, facade: Any) -> None:
        if self._writer is not None and self._writer.phase.value in {"active", "partial"}:
            raise RuntimeError("NexusSink session facade cannot change during a write")
        self._session_facade = facade

    def _release_terminal_lease(self) -> None:
        if self._transaction_owners is None:
            return
        owners = self._transaction_owners[2]
        try:
            for role in tuple(owners):
                self._transaction.release_lease_owner(
                    self._lease, role, owners[role]
                )
                del owners[role]
        except BaseException:
            if self.append_preflight is not None:
                self.append_preflight._terminal(
                    self.append_preflight._cleanup_failure_state())
            raise
        if not owners:
            self._transaction_owners = None
            self._extension_owner = None
            self._pending_append_decision = None
            self._epoch_decision = None

    def _settle_unstarted_transaction(self) -> None:
        snapshot = self._transaction.snapshot()
        if snapshot.phase.value == "aborted":
            self._release_terminal_lease()
            return
        if snapshot.pending_actions:
            if snapshot.cleanup_token is None:
                raise RuntimeError("pending output cleanup has no exact owner")
            self._transaction.retry_cleanup(snapshot.cleanup_token)
        self._transaction.abandon(self._lease)
        self._release_terminal_lease()

    def _typed_terminal(
        self, snapshot: TransactionSnapshot,
    ) -> NexusTerminalResult:
        if snapshot.phase is TransactionPhase.COMMITTED:
            writer = self._writer
            if writer is None:
                raise RuntimeError("committed Nexus transaction lost its writer")
            outcome = writer.finish()
            result = NexusTerminalResult(
                NexusTerminalDisposition.COMMITTED,
                snapshot,
                outcome.stream_terminal,
            )
        elif snapshot.phase is TransactionPhase.ABORTED:
            result = NexusTerminalResult(
                NexusTerminalDisposition.ABORTED, snapshot, None,
            )
        else:
            raise RuntimeError(
                f"Nexus transaction is not terminal: {snapshot.phase.value}"
            )
        if self._terminal_result is not None and result != self._terminal_result:
            raise RuntimeError("Nexus terminal retry changed its exact result")
        self._terminal_result = self._terminal_result or result
        return self._terminal_result

    def _abort_composed(self) -> NexusTerminalResult:
        if self._terminal_result is not None:
            return self._terminal_result
        writer = self._writer
        phase = self._transaction.snapshot().phase.value
        if writer is not None and writer.phase.value == "finished" and phase == "cleanup-pending":
            snapshot = self._transaction.snapshot()
            self._transaction.retry_cleanup(snapshot.cleanup_token)
            phase = self._transaction.snapshot().phase.value
        if (writer is not None and writer.phase.value == "finished"
                and phase in {"epoch-committed", "committed"}):
            if phase == "epoch-committed":
                self._transaction.commit_stream(self._attempt, lease=self._lease)
            self._release_terminal_lease()
        else:
            if writer is not None and writer.phase.value not in {"aborted", "finished"}:
                writer.abort()
            if self._attempt is None:
                self._settle_unstarted_transaction()
            else:
                snapshot = self._transaction.abort_stream(
                    self._attempt, lease=self._lease,
                    # The fast route keeps nothing it has not verified: a failed write removes its own partial and
                    # the next Run reprocesses the scan (his "Fix in packet B", 2026-11-11).
                    retain_partial=bool(writer and writer.written_labels and self._replacement is None
                                        and not self.rollback_until_commit and not self._transaction.fast_regenerable),
                )
                if snapshot.partial_path:
                    warnings.warn(f"writer abort preserved non-final data at {snapshot.partial_path}", RuntimeWarning, stacklevel=2)
                self._release_terminal_lease()
        if self.append_preflight is not None:
            state = (
                AppendPreflightState.COMMITTED
                if self._transaction.snapshot().phase.value == "committed"
                else AppendPreflightState.ABORTED
            )
            self.append_preflight._terminal(state)
        return self._typed_terminal(self._transaction.snapshot())

    def _prepare_transaction(self):
        if self._existing_append_intent is not None and self.append_preflight is None:
            if not self._existing_append_pending:
                raise RuntimeError("existing Append qualification already failed")
            self._existing_append_pending = False
            try:
                self.append_preflight = prepare_append_preflight(
                    self.path,
                    self._existing_append_intent,
                    committed_prefix=self._existing_append_prefix,
                    file_lock=self.file_lock,
                    before_admit=self._require_current_append_target,
                    in_place=self._in_place_append,
                    durable_fsync=self.durable_fsync,
                    fast_if_absent=self._in_place_append,
                )
            except AppendPreflightCleanupError as error:
                self.append_preflight = error.owner
                raise
        if self.append_preflight is not None:
            try:
                with (nullcontext() if self.file_lock is None else self.file_lock):
                    self._require_current_append_target()
            except BaseException as primary:
                try:
                    self.append_preflight.abort()
                except BaseException as cleanup:
                    raise primary from cleanup
                raise
            binding = self.append_preflight._consume(self.path)
            self._transaction = binding.transaction
            # A finite Append whose admission found no output was admitted to the fast route (B-2): the writer
            # follows the transaction, the one owner of that decision.
            if binding.transaction.fast_regenerable:
                self._fast_regenerable = True
            self._lease = binding.lease
            self._transaction_owners = (
                binding.transaction_owner,
                binding.target_owner,
                binding.owners,
            )
            try:
                self._attempt = binding.transaction.begin_stream(
                    admission=binding.transaction.admission,
                    transaction_owner=binding.transaction_owner,
                    target_owner=binding.target_owner,
                    lease=binding.lease,
                    file_lock=self.file_lock,
                    seed_mode=(
                        StreamSeedMode.IN_PLACE
                        if binding.transaction.in_place
                        # A fast fresh Append has no base to preserve: it starts empty, as a finite Overwrite does.
                        else StreamSeedMode.EMPTY_REPLACEMENT
                        if binding.transaction.fast_regenerable
                        else StreamSeedMode.PRESERVE_BASE
                    ),
                )
            except BaseException as primary:
                try:
                    self._settle_unstarted_transaction()
                except BaseException as cleanup:
                    self.append_preflight._terminal(
                        self.append_preflight._cleanup_failure_state())
                    raise primary from cleanup
                self.append_preflight._terminal(AppendPreflightState.ABORTED)
                raise
            return binding.decision
        coordinator = get_output_transaction_coordinator()
        transaction_owner = OwnerToken("nexus-sink-transaction")
        target_owner = OwnerToken("nexus-sink-target")
        owners = {role: OwnerToken(f"nexus-sink-{role.value}") for role in LeaseOwner}
        with (nullcontext() if self.file_lock is None else self.file_lock):
            self._require_current_append_target()
            transaction = coordinator.admit(
                self.path,
                transaction_owner=transaction_owner,
                target_owner=target_owner,
                durable_fsync=self.durable_fsync,
                fast_regenerable=self._fast_regenerable,
            )
            if self.create_new and transaction.admission.snapshot.exists:
                raise ValueError("CREATE_NEW_TARGET_EXISTS")
            lease = transaction.acquire_lease(
                admission=transaction.admission,
                transaction_owner=transaction_owner,
                target_owner=target_owner,
                owners=owners,
            )
            self._transaction, self._lease = transaction, lease
            self._transaction_owners = (transaction_owner, target_owner, owners)
            if self._replacement is not None or self.replacement_target_state is not None:
                try:
                    snapshot = transaction.admission.snapshot
                    if self._replacement is not None and snapshot != self._replacement[0]:
                        raise ValueError("TARGET_SNAPSHOT_CHANGED")
                    if self.replacement_target_state is not None:
                        size, mtime_ns, _ctime_ns, device, inode = self.replacement_target_state
                        if (not snapshot.exists or (snapshot.size, snapshot.mtime_ns, snapshot.device, snapshot.inode)
                                != (size, mtime_ns, device, inode)):
                            raise ValueError("TARGET_CHANGED_SINCE_CLASSIFICATION")
                except BaseException as primary:
                    try: self._settle_unstarted_transaction()
                    except BaseException as cleanup: raise primary from cleanup
                    self._scan = self._plan = None; raise
        try:
            if self.same_run_intent is not None:
                if transaction.admission.snapshot.exists and not self.overwrite:
                    raise ValueError(
                        "existing target requires an exact Append preflight")
                decision = begin_same_run_lineage(self.same_run_intent)
            else:
                decision = None
        except BaseException as primary:
            try:
                self._settle_unstarted_transaction()
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        if decision is not None and decision.disposition is not AppendDisposition.WRITE:
            transaction.abandon(lease)
            self._release_terminal_lease()
            raise AppendRefused(decision)
        try:
            self._attempt = transaction.begin_stream(
                admission=transaction.admission,
                transaction_owner=transaction_owner,
                target_owner=target_owner,
                lease=lease,
                file_lock=self.file_lock,
                seed_mode=(
                    StreamSeedMode.EMPTY_REPLACEMENT
                    if self.overwrite
                    else StreamSeedMode.PRESERVE_BASE
                ),
            )
        except BaseException as primary:
            try:
                self._settle_unstarted_transaction()
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        return decision

    def _require_current_append_target(self) -> None:
        if not self.path.exists():
            return
        if self.overwrite:
            # `create_new` already refuses an existing target with its own,
            # more precise message (`CREATE_NEW_TARGET_EXISTS`), and it refuses
            # EVERY existing target rather than only unrecognized ones.  Letting
            # this guard fire first would replace a specific contract with a
            # vaguer one and change an established diagnostic.
            if not self.create_new:
                self._require_replaceable_target()
            return
        with h5py.File(self.path, "r") as existing:
            require_current_writable_processed_groups(
                existing,
                self.entry,
                container=self.path,
            )

    def _require_replaceable_target(self) -> None:
        """Refuse to REPLACE an existing file that is not an xdart result.

        OWNER-GATE-RAW-TARGET-20260905, approved by the maintainer.

        Overwrite deliberately skipped the positive existing-target admission
        that Append performs, on the reading that Replace means "whatever is
        there, replace it".  A real two-scan directory Run turned that into raw
        data loss: scan B's external detector member occupied scan A's generated
        output slot, so A's transaction backed it up, replaced it with A's
        processed result, and the Run then skipped B and reported
        FINISHED/CLEANED.  The backup/swap worked exactly as designed -- it was
        AUTHORIZED for the wrong kind of target, which is an ADMISSION error and
        is why no amount of rollback machinery would have helped.

        POSITIVE RECOGNITION, not a raw-negative guess.  The check is
        `is_current_processed_xdart_path`: current schema name and version AND
        real integrated result content.  A filename or suffix is never
        sufficient, and the broad `has_processed_output_markers_*` helper is NOT
        used here -- it is documented as raw-NEGATIVE recognition, and arbitrary
        result-group names or resolved external entries can satisfy it.

        WHAT IS REFUSED, deliberately and with the operator's remedy in the
        message: raw containers, unrecognized files, damaged/unreadable files
        (the recognizer returns False rather than guessing), and historical
        outputs outside the supported schema family. The owner-approved v2
        q/chi layout is positively recognizable and may be replaced by a fresh
        v3 result, but must not be appended to or migrated in place.

        Once per existing target, at the admitted-target boundary, BEFORE any
        backup, truncation or writer mutation.  Nothing per frame.
        """
        if is_current_processed_xdart_path(self.path, self.entry):
            return
        raise ValueError(
            f"refusing to replace {os.fspath(self.path)!r}: it exists and is "
            "not a current xdart processed result, so it may be raw data or "
            "another program's file. Replacing it would destroy it. Choose a "
            "different output folder, or move or delete that file deliberately."
        )

    def begin(self, scan: Scan, plan: ReductionPlan) -> None:
        if self._writer is not None and self._writer.phase.value in {"active", "partial"}:
            raise RuntimeError("NexusSink.begin called before the prior writer terminated")
        self._scan = scan
        self._plan = plan
        self._perf_nexus_enabled = _performance_timing_enabled()
        with self._perf_nexus_lock:
            self._perf_nexus_write = 0.0
            self._perf_nexus_flush = 0.0
        if not self._source_snapshots:
            snapshots = (scan.extra or {}).get("source_snapshots") or {}
            from xrd_tools.reduction.provenance_config import jsonable_run_value
            self._source_snapshots = {
                str(path): jsonable_run_value(
                    snapshot, path=f"source_snapshot[{path!r}]",
                )
                for path, snapshot in snapshots.items()
            }
        self._writer = None
        self._attempt = None
        self._terminal_result = None
        self._deferred_publication_drops.clear()
        self._pending_record_writes.clear()
        self._settled_buffered_drop_labels.clear()
        self._primary_mode_1d, self._primary_mode_2d = _plan_mode_keys(plan)
        # GI-CORRECTIONS-1222: the Run's record header, once (None without GI correction science)
        self._gi_record_header = None
        if getattr(plan, "gi_corrections", None) is not None and plan.gi is not None:
            from xrd_tools.io.gi_record import gi_record_header
            self._gi_record_header = gi_record_header(plan.gi_corrections, plan.gi)
        finite_candidate = self._finite_candidate
        append_decision = (
            None if finite_candidate is not None else self._prepare_transaction()
        )
        try:
            replacement = self._replacement
            if finite_candidate is None:
                writer = NexusRecordWriter(
                    self.path,
                    entry=self.entry,
                    compression=self.compression,
                    overwrite=self.overwrite,
                    atomic=False,
                    flush_every=self.flush_every,
                    complete_record=self.complete_record,
                    source_base=self.source_base,
                    artifact_family=self.artifact_family,
                    file_lock=self.file_lock,
                    opener=open_nexus_writer,
                    transaction_binding=WriterTransactionBinding(
                        self._transaction, self._attempt, self._lease,
                    ),
                    append_decision=append_decision,
                    fast_regenerable=self._fast_regenerable,
                    defer_epoch_durability=self.rollback_until_commit,
                    replacement_dimension=(
                        None if replacement is None else replacement[1]
                    ),
                    replacement_labels=(
                        None if replacement is None else replacement[2]
                    ),
                    replacement_audit=(
                        None if replacement is None else replacement[3]
                    ),
                    replacement_selected_plan=(
                        None if replacement is None else replacement[4]
                    ),
                    replacement_gi_mode=(
                        None if replacement is None else replacement[5]
                    ),
                    replacement_source_execution=(
                        None if replacement is None else replacement[7]
                    ),
                    replacement_append_lineage=(
                        None if replacement is None else replacement[8]
                    ),
                )
            else:
                (
                    document,
                    request,
                    seed_binding,
                    candidate_binding,
                    prepared_manifest_admission,
                ) = finite_candidate
                if request is None:
                    if replacement is not None:
                        raise RuntimeError("cold finite document cannot replace a selected dimension")
                    writer = NexusRecordWriter.for_finite_document(
                        self.path, document, entry=self.entry,
                        source_base=self.source_base,
                        artifact_family=self.artifact_family,
                        file_lock=self.file_lock, compression=self.compression,
                        flush_every=self.flush_every,
                        append_decision=(
                            None if self.same_run_intent is None
                            else begin_same_run_lineage(self.same_run_intent)
                        ),
                    )
                else:
                    if replacement is None:
                        raise RuntimeError("finite candidate lost replacement facts")
                    writer = NexusRecordWriter.for_seeded_replacement(
                        self.path,
                        document,
                        request,
                        seed_binding,
                        candidate_binding,
                        entry=self.entry,
                        source_base=self.source_base,
                        artifact_family=self.artifact_family,
                        file_lock=self.file_lock,
                        replacement_dimension=replacement[1],
                        replacement_labels=replacement[2],
                        replacement_audit=replacement[3],
                        replacement_selected_plan=replacement[4],
                        replacement_gi_mode=replacement[5],
                        replacement_source_execution=replacement[7],
                        replacement_append_lineage=replacement[8],
                        prepared_manifest_admission=prepared_manifest_admission,
                        compression=self.compression,
                        flush_every=self.flush_every,
                    )
            self._writer = writer
            if self._session_facade is not None:
                writer.bind_session(self._session_facade)
            writer.begin(
                metadata=None if replacement is not None else scan.to_metadata(),
                primary_mode_1d=self._primary_mode_1d,
                primary_mode_2d=self._primary_mode_2d,
            )
            if self.append_preflight is not None:
                self.append_preflight._set_consumer(self._queue_append_decision)
            if (self.append_preflight is not None
                    or self.same_run_intent is not None
                    or self.allow_unbound_same_run):
                self._extension_owner = OwnerToken("same-run-extension")
        except BaseException as primary:
            try:
                if finite_candidate is not None:
                    if self._writer is not None and self._writer.phase.value not in {
                        "aborted", "finished",
                    }:
                        self._writer.abort()
                    self._scan = None
                    self._plan = None
                else:
                    self._abort_composed()
            except BaseException as cleanup:
                raise primary from cleanup
            raise

    @property
    def recorded_angular_support(self) -> str | None:
        """The output's recorded “Record angular coverage” choice as this sink's writer opened it ("off", "on" or
        None when it has no 1-D rows yet; COVERAGE-SUPPORT-20261013 contract B)."""
        return None if self._writer is None else self._writer.recorded_angular_support

    def bind_angular_support(self, enabled: bool) -> None:
        """The Run's resolved choice, bound to the open writer and to every writer this sink opens later."""
        self._angular_support_enabled = enabled
        if self._writer is not None:
            self._writer.bind_angular_support(enabled)

    @property
    def extension_owner(self):
        if self._extension_owner is None:
            raise RuntimeError("sink has no active same-run extension owner")
        return self._extension_owner

    def _live_extension_capability(self):
        writer = self._writer
        if (writer is None or self._transaction_owners is None
                or self._extension_owner is None
                or writer.phase.value not in {"active", "finished"}):
            return None
        preflight = self.append_preflight
        if preflight is not None:
            consumer = preflight._consumer
            if (preflight._state is not AppendPreflightState.BOUND
                    or getattr(consumer, "__self__", None) is not self
                    or getattr(consumer, "__func__", None)
                    is not type(self)._queue_append_decision):
                return None
            intent = preflight._intent
        elif type(self.same_run_intent) is AppendIntent:
            intent = self.same_run_intent
        else:
            return None
        return self.extend_live, self.extension_owner, intent

    def _queue_append_decision(self, decision) -> None:
        self._pending_append_decision = decision

    def _apply_pending_extension(self) -> None:
        decision = self._pending_append_decision
        if decision is None:
            return
        if self._writer.phase.value == "finished":
            self._open_owned_epoch(decision)
        else:
            self._writer.extend_append(decision)
        if self._pending_append_decision is decision:
            self._pending_append_decision = None

    @property
    def _reopens_in_place(self) -> bool:
        """Whether a reopened epoch writes the committed output in place: every
        ordinary reopen (maintainer, 2026-10-23); an explicit full-rollback
        request keeps its preserved copy."""
        return self._transaction.in_place or not self.rollback_until_commit

    def _unopened_in_place_epoch(self) -> bool:
        """Whether a queued epoch would reopen the committed output in place
        with nothing yet to write.

        Opening an in-place epoch writes into the committed output itself (its
        metadata at once), and there is no copy to restore.  So only a write or
        an epoch commit opens it: a flush has nothing to add, and a Stop drops
        it (:meth:`finish`), leaving the committed epochs exactly as they stand
        instead of changing that output and reporting the run aborted although
        nothing was added.
        """
        writer = self._writer
        return bool(
            self._pending_append_decision is not None
            and not self._pending_record_writes
            and writer is not None and writer.phase.value == "finished"
            and self._transaction is not None
            and self._transaction.snapshot().phase is TransactionPhase.EPOCH_COMMITTED
            and self._reopens_in_place
        )

    def _open_owned_epoch(self, decision) -> None:
        transaction_owner, target_owner, _owners = self._transaction_owners
        try:
            self._attempt = self._transaction.begin_stream_epoch(
                self._attempt,
                admission=self._transaction.admission,
                transaction_owner=transaction_owner,
                target_owner=target_owner,
                lease=self._lease,
                in_place=self._reopens_in_place,
            )
            self._writer = None
            writer = NexusRecordWriter(
                self.path,
                entry=self.entry,
                compression=self.compression,
                overwrite=False,
                atomic=False,
                flush_every=self.flush_every,
                complete_record=self.complete_record,
                source_base=self.source_base,
                artifact_family=self.artifact_family,
                file_lock=self.file_lock,
                opener=open_nexus_writer,
                transaction_binding=WriterTransactionBinding(
                    self._transaction, self._attempt, self._lease,
                ),
                append_decision=decision,
                # A successor epoch extends an already committed artifact;
                # only the initial fresh finite Overwrite owns the terminal
                # science fast path.
                fast_regenerable=False,
                defer_epoch_durability=self.rollback_until_commit,
            )
            self._writer = writer
            if self._session_facade is not None:
                writer.bind_session(self._session_facade)
            writer.begin(
                metadata=self._scan.to_metadata(),
                primary_mode_1d=self._primary_mode_1d,
                primary_mode_2d=self._primary_mode_2d,
            )
            if self._angular_support_enabled is not None:  # a successor epoch keeps the Run's bound choice
                writer.bind_angular_support(self._angular_support_enabled)
        except BaseException as primary:
            try:
                self._abort_composed()
            except BaseException as cleanup:
                if self.append_preflight is not None:
                    self.append_preflight._terminal(
                        self.append_preflight._cleanup_failure_state())
                raise primary from cleanup
            raise

    def extend_live(self, owner, intent: AppendIntent):
        if owner is not self._extension_owner:
            raise RuntimeError("same-run extension requires the exact live owner")
        preflight = self.append_preflight
        prior = preflight._intent if preflight is not None else self.same_run_intent
        writer = self._writer
        if writer is None or writer.phase.value not in {
            "active", "finished",
        }:
            raise RuntimeError("same-run extension requires one owned writer")
        if preflight is not None:
            if intent == prior:
                return preflight._decision
            preflight.extend(intent)
            decision = preflight._decision
            if self._pending_append_decision is not decision:
                raise RuntimeError(
                    "bound Append preflight did not queue its exact decision"
                )
            return decision
        if prior is None:
            if not self.allow_unbound_same_run:
                raise RuntimeError("same-run extension has no bound source owner")
            if writer.phase.value != "active":
                raise RuntimeError(
                    "first same-run lineage must bind before writer finalization"
                )
            decision = begin_same_run_lineage(intent)
            if decision.disposition is not AppendDisposition.WRITE:
                raise AppendRefused(decision)
            writer.adopt_append(decision)
            self.same_run_intent = intent
            return decision
        base = self._pending_append_decision or self._epoch_decision or writer.append_decision
        decision = extend_same_run_lineage(
            base, prior, intent)
        if decision.disposition is AppendDisposition.REFUSE:
            raise AppendRefused(decision)
        if intent == prior:
            return decision
        self.same_run_intent = intent
        self._queue_append_decision(decision)
        return decision

    def write(self, frame: Frame, reduction: FrameReduction) -> None:
        return self._write_or_replace(frame, reduction, replace_existing=False)

    def write_batch(self, items: Iterable[tuple[Frame, FrameReduction]]) -> None:
        self._write_batch(tuple(items), replace_existing=False)

    def _write_or_replace(
        self, frame: Frame, reduction: FrameReduction, *, replace_existing: bool,
    ) -> None:
        dropped = self._write_batch(
            ((frame, reduction),), replace_existing=replace_existing,
        )
        return frozenset(dropped[0])

    def _write_batch(self, items: tuple[tuple, ...], *, replace_existing: bool
                     ) -> tuple[tuple[ResultMode, ...], ...]:
        if not items:
            return ()
        if replace_existing:
            self._drain_pending_record_writes(force=True)
        writer = self._writer
        if writer is None:
            raise RuntimeError("NexusSink.write called before begin().")
        self._apply_pending_extension()
        writer = self._writer
        for frame, reduction in items: self.worker_process(frame, reduction)
        prepared = tuple(self._prepare_frame_write(
            frame, reduction, replace_existing=replace_existing,
        ) for frame, reduction in items)
        if self._nexus_record_batch_size is not None and not replace_existing:
            for (_frame, reduction), (record, dropped) in zip(items, prepared):
                key = id(reduction)
                self._pending_record_writes.append((record, dropped, key))
                if self._defer_publication_drop_settlement:
                    self._deferred_publication_drops[key] = dropped
            self._drain_pending_record_writes(force=False)
            return tuple(dropped for _record, dropped in prepared)
        records = tuple(record for record, _dropped in prepared)
        if self._perf_nexus_enabled:
            started = time.perf_counter()
            try:
                self._write_records(writer, records)
            finally:
                self._record_nexus_perf("write", started)
        else:
            self._write_records(writer, records)
        for (frame, reduction), (_record, dropped) in zip(items, prepared):
            if self._defer_publication_drop_settlement:
                self._deferred_publication_drops[id(reduction)] = dropped
            else:
                for mode in dropped:
                    writer.drop_publication(int(frame.index), mode)
        return tuple(dropped for _record, dropped in prepared)

    def _drain_pending_record_writes(self, *, force: bool) -> None:
        size = self._nexus_record_batch_size
        writer = self._writer
        if size is None or writer is None:
            return
        while self._pending_record_writes and (
            force or len(self._pending_record_writes) >= size
        ):
            count = len(self._pending_record_writes) if force else size
            batch = tuple(self._pending_record_writes[:count])
            del self._pending_record_writes[:count]
            try:
                records = tuple(item[0] for item in batch)
                if self._perf_nexus_enabled:
                    started = time.perf_counter()
                    try:
                        self._write_records(writer, records)
                    finally:
                        self._record_nexus_perf("write", started)
                else:
                    self._write_records(writer, records)
                for record, dropped, key in batch:
                    if self._defer_publication_drop_settlement:
                        if record.label not in self._settled_buffered_drop_labels:
                            continue
                        self._settled_buffered_drop_labels.remove(record.label)
                        self._deferred_publication_drops.pop(key, None)
                    for mode in dropped:
                        writer.drop_publication(record.label, mode)
            except BaseException:
                abandoned = batch + tuple(self._pending_record_writes)
                self._pending_record_writes.clear()
                self._companion_record_writes.clear()
                for record, _dropped, key in abandoned:
                    self._settled_buffered_drop_labels.discard(record.label)
                    self._deferred_publication_drops.pop(key, None)
                raise

    def _prepare_frame_write(self, frame: Frame, reduction: FrameReduction, *,
                             replace_existing: bool
                             ) -> tuple[RecordWrite, tuple[ResultMode, ...]]:
        mode_1d = str(getattr(reduction, "mode_1d", None)
                      or self._primary_mode_1d or DEFAULT_MODE_KEY)
        mode_2d = str(getattr(reduction, "mode_2d", None)
                      or self._primary_mode_2d or DEFAULT_MODE_KEY)
        result_1d = reduction.result_1d
        result_2d = reduction.result_2d
        drop_1d = result_1d is not None and not np.isfinite(
            np.asarray(result_1d.intensity, dtype=float)
        ).any()
        signed = _signed_point_difference(frame.metadata)
        drop_2d = result_2d is not None and self._unusable_2d(result_2d, signed=signed)
        dropped = tuple(
            mode for mode, dropped in (
                (ResultMode.one_d(mode_1d), drop_1d),
                (ResultMode.two_d(mode_2d), drop_2d),
            ) if dropped
        )
        if self._replacement is not None:
            reduction.write_frame_record = False
        record = self._write_frame_record(
            frame, reduction,
            result_1d=None if drop_1d else result_1d,
            result_2d=None if drop_2d else result_2d,
            mode_1d=mode_1d,
            mode_2d=mode_2d,
            replace_existing=replace_existing,
        )
        extras = reduction.extra_results_2d
        if extras:
            companions = []
            for key, extra in extras.items():
                if self._unusable_2d(extra, signed=signed):
                    dropped += (ResultMode.two_d(str(key)),)
                    continue
                companions.append(self._write_frame_record(
                    frame, reduction, result_1d=None, result_2d=extra,
                    mode_1d=mode_1d, mode_2d=str(key),
                    replace_existing=replace_existing,
                ))
            if companions:
                self._companion_record_writes[int(frame.index)] = tuple(companions)
        return record, dropped

    @staticmethod
    def _unusable_2d(result_2d: IntegrationResult2D, *, signed: bool = False) -> bool:
        intensity_2d = np.asarray(result_2d.intensity, dtype=float)
        return bool(
            not np.isfinite(intensity_2d).any()
            or (not signed and (intensity_2d == -1.0).mean() >= 0.95)
            or not np.isfinite(np.asarray(result_2d.radial, dtype=float)).any()
            or not np.isfinite(np.asarray(result_2d.azimuthal, dtype=float)).any()
        )

    def _write_records(self, writer, records: tuple[RecordWrite, ...]) -> None:
        """Write *records*, then each frame's companion 2-D modes."""
        writer.write_batch(records)
        if not self._companion_record_writes:
            return
        companions = tuple(
            companion for record in records
            for companion in self._companion_record_writes.pop(int(record.label), ())
        )
        if companions:
            writer.write_batch(companions)

    def _settle_deferred_publication_drops(
        self, frame: Frame, reduction: FrameReduction,
    ) -> None:
        key = id(reduction)
        label = int(frame.index)
        if any(item[0].label == label for item in self._pending_record_writes):
            self._deferred_publication_drops.pop(key, None)
            self._settled_buffered_drop_labels.add(label)
            return
        modes = self._deferred_publication_drops.pop(key, ())
        writer = self._writer
        if writer is None and modes:
            raise RuntimeError("deferred publication drop lost its writer")
        for mode in modes:
            writer.drop_publication(int(frame.index), mode)

    def worker_process(self, frame: Frame, reduction: FrameReduction) -> None:
        """Prepare the persisted thumbnail on the parallel reduction worker."""
        if reduction.thumbnail is not None:
            return
        worker_prep = reduction._worker_thumbnail_prep
        prepared = self._prepare_frame_thumbnail(
            frame,
            corrected_image=reduction.corrected_image,
            resolved_mask=(
                _THUMBNAIL_MASK_UNSET
                if worker_prep is None
                else worker_prep.resolved_mask
            ),
            # the background the reduction subtracted, resolved with this sink's plan (AUD-7)
            **({} if worker_prep is None or worker_prep.background is None
               or worker_prep.plan is not self._plan
               else {"background": worker_prep.background}),
        )
        reduction.thumbnail, reduction._thumbnail_mask_baked = prepared

    def _prepare_frame_thumbnail(
        self,
        frame: Frame,
        *,
        corrected_image: np.ndarray | None = None,
        resolved_mask: np.ndarray | None | object = _THUMBNAIL_MASK_UNSET,
        background: np.ndarray | None | object = _THUMBNAIL_BACKGROUND_UNSET,
    ) -> tuple[np.ndarray | None, bool]:
        from xrd_tools.io.nexus_record import make_thumbnail_array

        if not self.write_thumbnails or frame.image is None:
            return None, False
        raw = np.asarray(frame.image)
        if corrected_image is None:
            # The worker skips the corrected copy for this sink, so apply the
            # plan's flat and dark here as the reduction does, with the
            # background the reduction subtracted when it is given (AUD-7).
            plan = self._plan
            if plan is not None and _signed_point_difference(frame.metadata):
                plan = replace(plan, dark=None)
            if background is _THUMBNAIL_BACKGROUND_UNSET:
                background = (frame.background if plan is None
                              else _dark_corrected_background(frame, plan))
            if background is not None:
                bg = np.asarray(background)
                if bg.shape != () and bg.shape != raw.shape:
                    background = None
            image = _thumbnail_corrected_image(
                raw, background,
                None if plan is None else plan.flat,
                None if plan is None else plan.dark,
            )
            owns_image = True
        else:
            image = np.asarray(corrected_image, dtype=np.float32)
            owns_image = False
        if resolved_mask is _THUMBNAIL_MASK_UNSET:
            plan = self._plan
            static_mask = None
            if plan is not None:
                static_mask = _as_bool_mask(
                    plan.mask, "ReductionPlan.mask", image_shape=raw.shape,
                )
                static_mask = _combined_mask(static_mask, frame.mask, raw.shape)
            resolved_mask = detector_value_mask(
                static_mask, raw,
                enabled=bool(plan is not None and plan.mask_saturation),
                saturation=None if plan is None else plan.saturation,
            )
            if plan is not None and not isinstance((frame.metadata or {}).get("point_images"), Mapping):
                threshold_mask = _threshold_mask(raw, plan)
                if threshold_mask is not None:
                    resolved_mask = (threshold_mask if resolved_mask is None
                                     else resolved_mask | threshold_mask)
        return (
            make_thumbnail_array(
                image,
                mask=resolved_mask,
                _owned=owns_image,
                max_size=self.thumbnail_max,
            ),
            resolved_mask is not None,
        )

    def _write_frame_record(
        self,
        frame: Frame,
        reduction: FrameReduction,
        *,
        result_1d: IntegrationResult1D | None,
        result_2d: IntegrationResult2D | None,
        mode_1d: str,
        mode_2d: str,
        prepared: tuple[np.ndarray | None, bool] | None = None,
        replace_existing: bool = False,
    ) -> RecordWrite:
        thumb, mask_baked = reduction.thumbnail, reduction._thumbnail_mask_baked
        path = getattr(frame, "source_path", None)
        source_snapshot = self._source_snapshots.get(str(path), {})
        if self._replacement is not None:
            fact = getattr(frame, "source_identity", None)
            if not isinstance(fact, Mapping) or int(fact.get("label", -1)) != int(frame.index):
                raise ValueError("replacement frame lost its detached source fact")
            frame.source_frame_index = int(fact["frame_index"])
            source_snapshot = {key: value for key, value in fact["snapshot"].items() if value is not None}; path = fact["path"]
        dependency = (getattr(frame, "background_dependency_bytes", None),
                      getattr(frame, "background_dependency_fingerprint", None))
        configuration = self._run_configuration or {}; active = configuration.get("background") if "background" in configuration else None
        if active is not None and (None in dependency or __import__("json").loads(dependency[0])["policy"] != active): raise ValueError("active Background policy requires its exact frame dependency")
        if active is None and any(value is not None for value in dependency): raise ValueError("inactive Background policy forbids a frame dependency")
        point = (frame.metadata or {}).get("point_images")
        constituents = ()
        policy = None
        if isinstance(point, Mapping):
            from xrd_tools.sources.point_images import PointImagePolicy
            policy = PointImagePolicy.from_dict({key: point[key] for key in ("images_per_point", "operation", "image_index", "reverse")}).to_dict()
            fact = getattr(frame, "source_identity", None)
            constituents = (tuple({**member, "source_snapshot": {key: value for key, value in member["source_snapshot"].items() if value is not None}} for member in fact.get("source_constituents", ())) if isinstance(fact, Mapping) else ())
            if not constituents:
                constituents = tuple({"source_path": locator["path"], "source_frame_index": int(locator["frame"]), "source_snapshot": self._source_snapshots.get(str(locator["path"]), {})} for locator in point["raw_locators"])
            path, source_snapshot = None, {}
        return RecordWrite(
            label=int(frame.index),
            result_1d=result_1d,
            result_2d=result_2d,
            mode_1d=mode_1d,
            mode_2d=mode_2d,
            thumbnail=thumb,
            thumbnail_mask_baked=mask_baked,
            mask_baked=mask_baked,
            source_path=path,
            source_frame_index=0 if constituents else int(getattr(frame, "source_frame_index", None) or 0),
            source_snapshot=source_snapshot,
            source_constituents=constituents,
            point_images=policy,
            timestamp=(getattr(frame, "metadata", None) or {}).get("timestamp"),
            metadata=dict(
                getattr(reduction, "metadata", None)
                or getattr(frame, "metadata", None)
                or {}
            ),
            write_frame_record=bool(getattr(reduction, "write_frame_record", True)),
            replace_existing=replace_existing,
            background_dependency_bytes=dependency[0],
            background_dependency_fingerprint=dependency[1],
            # the Run's support describes the primary 1-D result only; companions and dropped rows carry none
            angular_support=(getattr(reduction, "angular_support_1d", None)
                             if result_1d is not None and result_1d is reduction.result_1d else None),
            gi_corrections=self._gi_record_write(reduction, result_1d, result_2d, mode_2d),
        )

    def _gi_record_write(self, reduction: FrameReduction, result_1d, result_2d, mode_2d: str):
        """The frame's GI record facts and this record's outputs' applied states (GI-CORRECTIONS-1222), or None."""
        header = self._gi_record_header
        facts = getattr(reduction, "gi_corrections", None)
        if header is None and facts is None:
            return None
        if header is None or facts is None:
            raise ValueError("a frame's GI correction facts must match the Run's GI correction settings")
        from xrd_tools.io.gi_record import GIRecordWrite, applied_state_text, gi_record_row
        outputs, spec = facts["outputs"], self._plan.gi_corrections
        key_2d = "2d" if str(mode_2d) == str(self._primary_mode_2d) else f"2d:{mode_2d}"

        def applied(result, key):
            if result is None:
                return None
            if key not in outputs:
                raise ValueError(f"the frame's GI facts lack the applied state of its {key} output")
            return applied_state_text(outputs[key], spec)
        return GIRecordWrite(header=header, row=gi_record_row(facts),
                             applied_1d=applied(result_1d, "1d"), applied_2d=applied(result_2d, key_2d))

    def replace(self, frame: Frame, reduction: FrameReduction):
        return self._write_or_replace(frame, reduction, replace_existing=True)

    def flush(self, *, force: bool = False) -> None:
        if self._writer is None:
            return
        if not self._unopened_in_place_epoch():
            self._apply_pending_extension()
        if self._writer.phase.value == "finished":
            return
        self._drain_pending_record_writes(force=force)
        if self._perf_nexus_enabled:
            started = time.perf_counter()
            try:
                self._writer.flush(force=force)
            finally:
                self._record_nexus_perf("flush", started)
        else:
            self._writer.flush(force=force)

    def _record_nexus_perf(self, kind: str, started: float) -> None:
        elapsed = max(0.0, time.perf_counter() - started)
        with self._perf_nexus_lock:
            if kind == "write":
                self._perf_nexus_write += elapsed
            else:
                self._perf_nexus_flush += elapsed

    def perf_snapshot(self) -> dict[str, float]:
        if not self._perf_nexus_enabled:
            return {}
        with self._perf_nexus_lock:
            values = {
                "sink_nexus_write": self._perf_nexus_write,
                "sink_nexus_flush": self._perf_nexus_flush,
            }
        if self._writer is not None:
            values.update(self._writer.perf_snapshot())
        return values

    def _writer_finalization(self, writer: NexusRecordWriter) -> WriterFinalization:
        if self._replacement is not None: return WriterFinalization()
        scan = self._scan
        plan = self._plan
        if scan is None:
            raise RuntimeError("NexusSink has no bound scan values")
        from xrd_tools import __version__ as _xrd_tools_version
        from xrd_tools.core.geometry import Diffractometer
        from xrd_tools.reduction.provenance_config import build_reduction_config

        scan_data = (
            None
            if self.incremental_finalization
            else (scan.to_scan_data() if writer.fresh else None)
        )
        if plan is None:
            config = inputs = None
        else:
            config, inputs = build_reduction_config(
                (scan, plan), include_inputs=writer.fresh
            )
            if self._run_configuration is not None:
                from xrd_tools.reduction.provenance_config import gi_aligned_run_configuration
                # a GI Run records the settings it ran: its modes and its freeze's ranges (G1)
                config["run_configuration"] = gi_aligned_run_configuration(
                    self._run_configuration, config,
                )
            if self._source_execution is not None:
                config["source_execution"] = copy.deepcopy(
                    self._source_execution,
                )
            average = (scan.extra or {}).get("average_scan_provenance")
            if average is not None:
                config["average_scan_v1"] = copy.deepcopy(average)
        geometry = scan.geometry if self.complete_record else None
        return WriterFinalization(
            scan_data=scan_data,
            frame_indices=(tuple(int(x) for x in scan.frame_indices)
                           if scan_data is not None else ()),
            geometry=geometry,
            diffractometer=(geometry if isinstance(geometry, Diffractometer)
                            else None),
            provenance_config=config,
            provenance_inputs=inputs,
            program_version=_xrd_tools_version,
            detector_calibration=(scan.extra or {}).get("detector_calibration"),
            global_mask=(scan.extra or {}).get("global_mask"),
            detector_shape=(scan.extra or {}).get("detector_shape"),
            flatfield=(scan.extra or {}).get("flatfield"),
            darkcurrent=(scan.extra or {}).get("darkcurrent"),
            average_finite_counts=(scan.extra or {}).get(
                "average_finite_counts",
            ),
        )

    def truncate_epoch(self, written_labels) -> None:
        writer = self._writer
        if writer is None or writer.append_decision is None:
            return
        if self.append_preflight is not None:
            self.append_preflight.truncate(written_labels)
            return
        if self.same_run_intent is None:
            raise RuntimeError("pending lineage has no same-run source owner")
        decision = self._pending_append_decision or writer.append_decision
        decision, self.same_run_intent = truncate_append_epoch(
            decision, self.same_run_intent, written_labels)
        self._queue_append_decision(decision)

    def commit_epoch(self, result: ReductionResult):
        if self._finite_candidate is not None:
            raise RuntimeError("finite candidate does not support epoch commit")
        if getattr(result, "cancelled", False):
            raise RuntimeError("a cancelled result cannot commit a live epoch")
        if self._writer is None:
            raise RuntimeError("epoch commit requires an owned Append-lineage writer")
        self._apply_pending_extension()
        self._drain_pending_record_writes(force=True)
        writer = self._writer
        if writer.phase.value == "active":
            writer.finish(self._writer_finalization(writer))
        else:
            writer.finish()
        anchor = seal_append_epoch(writer.append_decision)
        self._transaction.commit_stream_epoch(self._attempt, lease=self._lease)
        self._epoch_decision = anchor
        if self.append_preflight is not None:
            self.append_preflight._commit_epoch(anchor)
        return anchor

    def _finish_finite_candidate(self, result: ReductionResult) -> None:
        if getattr(result, "failed", False):
            self._abort_external_publication()
            raise RuntimeError("failed finite candidate cannot be prepared")
        self._drain_pending_record_writes(force=True)
        writer = self._writer
        replacement = self._replacement
        if writer is None or replacement is None:
            raise RuntimeError("finite Nexus finish lost its candidate writer")
        cancelled = bool(
            getattr(result, "cancelled", False)
            or replacement[6] is not None
            and replacement[6].is_set()
        )
        has_rows = bool(
            writer._row_cursors.get(f"integrated_{replacement[1]}", {})
        )
        if cancelled or not has_rows:
            if writer.phase.value not in {"aborted", "finished"}:
                writer.abort()
            self._scan = None
            self._plan = None
            return None
        writer.finish()
        self._scan = None
        self._plan = None
        return None

    def _prepare_external_publication(
        self, result: ReductionResult,
    ) -> WriterOutcome:
        if self._finite_candidate is None:
            raise RuntimeError("ordinary Nexus output cannot prepare external publication")
        self._finish_finite_candidate(result)
        writer = self._writer
        if writer is None:
            raise RuntimeError("finite publication preparation lost its writer")
        outcome = writer.finish()
        if (
            outcome.phase.value != "finished"
            or outcome.target != self.path
            or outcome.partial_path is not None
            or outcome.stream_terminal is not None
        ):
            raise RuntimeError("finite candidate did not reach a private finished state")
        return outcome

    def _abort_external_publication(self) -> WriterOutcome | None:
        if self._finite_candidate is None:
            raise RuntimeError("ordinary Nexus output has no external publication")
        writer = self._writer
        if writer is None:
            return None
        if writer.phase.value == "finished":
            return writer.finish()
        return writer.abort()

    def finish(self, result: ReductionResult) -> NexusTerminalResult | None:
        if self._finite_candidate is not None:
            raise RuntimeError(
                "finite candidate requires private external publication preparation"
            )
        if self._terminal_result is not None:
            return self._terminal_result
        if getattr(result, "cancelled", False) and self._unopened_in_place_epoch():
            self._pending_append_decision = None
        self._apply_pending_extension()
        self._drain_pending_record_writes(force=True)
        writer = self._writer
        if writer is None:
            raise RuntimeError("NexusSink finish has no transaction writer")
        if (writer.phase.value == "finished"
                and self._transaction.snapshot().phase is TransactionPhase.EPOCH_COMMITTED
                and self._pending_append_decision is None):
            self._scan = None
            self._plan = None
            return self._abort_composed()
        if self._replacement is not None and (getattr(result, "cancelled", False)
                or not writer._row_cursors.get(f"integrated_{self._replacement[1]}", {})):
            self._scan = None
            self._plan = None
            return self._abort_composed()
        if getattr(result, "cancelled", False) and not writer.written_labels:
            self._scan = None
            self._plan = None
            terminal = self._abort_composed()
            if self.append_preflight is not None:
                self.append_preflight._terminal(AppendPreflightState.ABORTED)
            return terminal
        if getattr(result, "cancelled", False):
            self.truncate_epoch(writer.written_labels)
            self._apply_pending_extension()
            writer = self._writer
        if (writer.phase.value == "finished"
                and self._transaction.snapshot().phase.value == "committed"
                and self._transaction_owners is None):
            self._scan = None
            self._plan = None
            return self._typed_terminal(self._transaction.snapshot())
        # A retry resumes the writer's frozen finite state machine; rebuilding
        # provenance/metadata here would create a second authority for it.
        if writer.phase.value != "active":
            writer.finish()
            if self._replacement is not None and self._replacement[6] is not None and self._replacement[6].is_set(): self._scan = self._plan = None; return self._abort_composed()
            snapshot = self._transaction.commit_stream(
                self._attempt, lease=self._lease,
            )
            self._release_terminal_lease()
            if self.append_preflight is not None:
                self.append_preflight._terminal(AppendPreflightState.COMMITTED)
            self._scan = None
            self._plan = None
            return self._typed_terminal(snapshot)
        try:
            finalization = self._writer_finalization(writer)
        except BaseException as primary:
            try:
                self._abort_composed()
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        writer.finish(finalization)
        if self._replacement is not None and self._replacement[6] is not None and self._replacement[6].is_set(): self._scan = self._plan = None; return self._abort_composed()
        snapshot = self._transaction.commit_stream(
            self._attempt, lease=self._lease,
        )
        self._release_terminal_lease()
        if self.append_preflight is not None:
            self.append_preflight._terminal(AppendPreflightState.COMMITTED)
        self._scan = None
        self._plan = None
        return self._typed_terminal(snapshot)

    def abort(self, result: ReductionResult | None) -> NexusTerminalResult | None:
        if self._finite_candidate is not None:
            if self._nexus_record_batch_size is not None:
                self._pending_record_writes.clear()
                self._settled_buffered_drop_labels.clear()
                self._deferred_publication_drops.clear()
            writer = self._writer
            if writer is not None and writer.phase.value not in {
                "aborted", "finished",
            }:
                writer.abort()
            self._scan = None
            self._plan = None
            return None
        if self._terminal_result is not None:
            return self._terminal_result
        if self._nexus_record_batch_size is not None:
            self._pending_record_writes.clear()
            self._settled_buffered_drop_labels.clear()
            self._deferred_publication_drops.clear()
        self._scan = None
        self._plan = None
        if self._transaction is not None and self._transaction_owners is not None:
            try:
                return self._abort_composed()
            except BaseException:
                if self.append_preflight is not None:
                    self.append_preflight._terminal(
                        self.append_preflight._cleanup_failure_state())
                raise
        if self._transaction is None:
            preflight = self.append_preflight
            if preflight is None:
                return None
            state = preflight.snapshot.state
            if state is AppendPreflightState.RESERVED:
                state = preflight.abort().state
            elif state is AppendPreflightState.RETRYABLE:
                state = preflight.retry_cleanup().state
            if state not in {
                AppendPreflightState.NOOP,
                AppendPreflightState.COMMITTED,
                AppendPreflightState.ABORTED,
            }:
                raise RuntimeError(
                    f"Append preflight cleanup remains unsettled: {state.value}"
                )
            return None
        return self._typed_terminal(self._transaction.snapshot())


@dataclass(frozen=True, slots=True)
class BoundOutputSinkGraph:
    """One immutable dynamic-admission graph and the exact sink it executes."""

    sink: ReductionSink | None
    families: frozenset[OutputSinkKind]
    nexus_sink: NexusSink | None = None
    transactional_xye_sink: TransactionalXYESink | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.families, frozenset)
                or not all(isinstance(item, OutputSinkKind)
                           for item in self.families)):
            raise TypeError("bound sink families must be a typed frozenset")
        if self.nexus_sink is not None and type(self.nexus_sink) is not NexusSink:
            raise TypeError("bound Nexus owner must be an exact NexusSink")
        if (
            self.transactional_xye_sink is not None
            and type(self.transactional_xye_sink) is not TransactionalXYESink
        ):
            raise TypeError(
                "bound XYE owner must be an exact TransactionalXYESink"
            )


def bind_dynamic_output_sink(value: object) -> BoundOutputSinkGraph:
    """Bind the finite P0 dynamic-sink envelope to its executable snapshot.

    Arbitrary providers and delegation proxies are deliberately unsupported:
    only exact built-ins and recursively rebuilt exact ``CompositeSink`` values
    can cross this admission boundary.
    """
    active: set[int] = set()

    def bind(node: object) -> BoundOutputSinkGraph:
        if node is None:
            return BoundOutputSinkGraph(None, frozenset(), None, None)
        node_type = type(node)
        direct = {
            MemorySink: OutputSinkKind.MEMORY,
            NexusSink: OutputSinkKind.NEXUS,
            TransactionalXYESink: OutputSinkKind.XYE,
        }
        if node_type in direct:
            return BoundOutputSinkGraph(
                node, frozenset({direct[node_type]}),
                node if node_type is NexusSink else None,
                node if node_type is TransactionalXYESink else None,
            )
        if node_type is not CompositeSink:
            raise UnclassifiedOutputSinkGraph(
                f"dynamic sink {node_type.__name__} is outside the supported envelope"
            )
        identity = id(node)
        if identity in active:
            raise UnclassifiedOutputSinkGraph("dynamic sink graph contains a cycle")
        active.add(identity)
        try:
            children = node.sinks
            if type(children) is not tuple:
                raise UnclassifiedOutputSinkGraph(
                    "CompositeSink children must be an immutable tuple"
                )
            bound_children = tuple(bind(child) for child in children)
            if any(child.sink is None for child in bound_children):
                raise UnclassifiedOutputSinkGraph(
                    "CompositeSink children must be supported sink values"
                )
        finally:
            active.remove(identity)
        executable = CompositeSink(tuple(
            child.sink for child in bound_children
        ))
        nexus_children = tuple(
            child.nexus_sink for child in bound_children
            if child.nexus_sink is not None
        )
        if len(nexus_children) > 1:
            raise UnclassifiedOutputSinkGraph(
                "dynamic CompositeSink has multiple Nexus transaction owners"
            )
        xye_children = tuple(
            child.transactional_xye_sink for child in bound_children
            if child.transactional_xye_sink is not None
        )
        if len(xye_children) > 1:
            raise UnclassifiedOutputSinkGraph(
                "dynamic CompositeSink has multiple XYE transaction owners"
            )
        return BoundOutputSinkGraph(
            executable,
            frozenset().union(*(child.families for child in bound_children)),
            nexus_children[0] if nexus_children else None,
            xye_children[0] if xye_children else None,
        )

    return bind(value)


@dataclass(slots=True)
class ReductionSession:
    """Incremental headless reduction engine for one scan/run.

    ``ReductionSession`` is the stateful counterpart to
    :func:`run_reduction`.  It owns the executor, per-thread pyFAI
    integrators, sink lifecycle, progress, and cancellation for the scan
    lifetime, so callers can feed chunks without rebuilding CSR-LUTs or
    reopening sinks every chunk.

    Streaming callers drive ``submit``/``pause``/``resume`` from one
    orchestrating thread; concurrent submitters are unsupported.  A streaming
    ``executor`` must also be asynchronous — ``submit()`` has to return before
    the submitted callable needs its decision — while its Future need expose
    only a blocking, no-argument ``result()``.  That is not structurally
    probeable, so an inline executor is unsupported for streaming (use chunked
    execution or an async adapter), not rejected up front.  An ``accept_cb``
    has shape ``(frame, publisher) -> int`` and publishes that exact attempt.

    The plan's flat and dark are read as they are at each frame (only the mask is
    snapshotted at construction).  Arrays the session derives from them once (the
    dark clipped for the Poisson variance, AUD-7) follow them at every ``process()``
    call and at a ``submit()`` with no frame in flight; changing a correction while
    frames are in flight is unsupported."""

    plan: ReductionPlan
    source: Scan | FrameSource
    sink: ReductionSink | Iterable[ReductionSink] | None = None
    chunk_size: int = 1
    clear_frame_images: bool = False
    progress_cb: ProgressCallback | None = None
    cancel_token: Any | None = None
    executor: Any | None = None
    gi_freeze_mode: str | None = None
    #: A caller's Stop while the GI freeze runs (GI-CORRECTIONS-1222 choice 8): asked between the freeze's native
    #: calculations and once after it, before any worker or writer starts; when it is true the session raises
    #: ``GIFreezeCancelled`` and nothing was started or opened. Only this callable is asked: a ``cancel_token``
    #: keeps its caller's own cancelled outcome.
    gi_freeze_cancelled: Callable[[], bool] | None = None
    # Execution policy.  "chunked" (default) keeps the existing
    # ``process(chunk)`` submit-then-drain-in-order loop.  "streaming" exposes
    # ``submit(frame)`` — each frame is dispatched to the persistent pool the
    # instant it is read (no chunk barrier), a bounded in-flight window keeps
    # the reader from outrunning integration, and ONE internal writer/consumer
    # thread drains completed reductions and calls the sink by frame index
    # (HDF5 is not thread-safe → exactly one thread ever touches the sink).
    execution: str = "chunked"
    # Max frames in flight (submitted but not yet written) in streaming mode.
    # ``None`` → 2× the pool's worker count.  This bounds peak memory and stops
    # the reader starving the pool.
    inflight_max: int | None = None
    # S2: whether completed FrameReduction objects (including full 2D arrays)
    # are retained in ``self._products`` for the session's lifetime.  True
    # (default) preserves the historical contract (``result.frames`` holds
    # every reduction — what headless run_reduction() callers consume).
    # False bounds memory for sink-driven runs where the data already lands
    # on disk per frame: ~1.4 MB/frame of 2D cake → ~14 GB retained on a
    # 10k-frame scan.  With False, ``result.frames`` is EMPTY — read results
    # back from the sink's output.  Replace/re-feed detection is tracked
    # independently (``_seen_idxs``), so A1 idempotency is unaffected.
    retain_products: bool = True
    # D7: per-degradation loud/graceful policy.  Default LOUD — a headless run
    # RAISES on missing-normalization / GI-all-dummy instead of writing bad
    # data; the xdart GUI passes StrictPolicy.graceful() (never abort a save).
    strict: StrictPolicy = field(default_factory=StrictPolicy.loud)
    # COVERAGE-SUPPORT-20261013: angular support capture (an AngularSupportPolicy; None = the default
    # policy; False = a path that never captures support, such as Average). Support never changes intensity.
    angular_support: Any = None
    # Contract B: the output's recorded choice as the sink opened it ("off", "on", None for a new output) and the
    # policy the Run adopted from it (the request when the Run creates the output), set when the session begins.
    recorded_angular_support: Any = field(default=None, init=False, repr=False)
    effective_angular_support: Any = field(default=None, init=False, repr=False)
    # H10-C1: ONE narrow synchronous acceptance-admission hook, invoked on the
    # CALLER thread inside submit() in publication order (§18.2) — Future bound,
    # the same undecided ticket queued, inventory staged, THEN this authority runs
    # and only its ACCEPTED opens the worker and writer — so an
    # accounting owner's `accepted` state is visible before any outcome, write
    # or public completion callback for that item can run.  It returns the
    # per-label attempt revision, which travels with the queued item onto every
    # FrameOutcomeReceipt.  Streaming-mode only; not an observer framework.
    # AUTHORITATIVE: publish/return one exact-int attempt; pre-publication
    # failure rejects, post-publication acceptance is final.
    accept_cb: Callable[[Frame, Callable[[int], None]], int] | None = None
    # H10-C1: ONE narrow per-item outcome receipt from the streaming writer
    # loop (see FrameOutcomeReceipt).  Not a general callback framework: a
    # single optional callable, streaming-mode only, exceptions caught+logged
    # so a listener can never kill the writer (T0-7/S1 discipline).
    outcome_cb: Callable[[FrameOutcomeReceipt], None] | None = None
    # Package-owned dynamic authorities.  Unlike observers, failures are sticky
    # and stop the write/publication path.
    outcome_authority_cb: Callable[[FrameOutcomeReceipt], None] | None = None
    written_authority_cb: Callable[[Frame, FrameReduction, int | None], None] | None = None
    batch_settled_authority_cb: Callable[[int], None] | None = None
    # Exact package-owned counterpart to the retained count authority above.
    # It runs only after every per-item settlement authority AND the count
    # authority (ScanSession's configured checkpoint owner) have succeeded.
    batch_settlement_authority_cb: (
        Callable[[WriterBatchSettlementReceipt], None] | None
    ) = None
    # The Run's WarmIntegrators, shared by its sessions: a session borrows worker integrators whose tables are built
    # and gives them back when it finishes cleanly. None builds them per session.
    integrator_reuse: WarmIntegrators | None = None
    # A Live scan's session: it starts with the frames one poll found and grows, so it keeps every granted worker.
    growing: bool = False
    # Frozen finite-Run candidate estimate; None when the caller has no Run-level census.
    remaining_frames: int | None = None
    scan: Scan = field(init=False)
    result: ReductionResult | None = field(default=None, init=False)
    integrator_provider_builds: int = field(default=0, init=False)
    _sink: ReductionSink = field(init=False, repr=False)
    _worker: Any | None = field(default=None, init=False, repr=False)
    _owns_worker: bool = field(default=False, init=False, repr=False)
    _integrators: _ReductionIntegratorProvider = field(init=False, repr=False)
    _plan_masks: dict[tuple[int, int], np.ndarray | None] = field(
        default_factory=dict, init=False, repr=False,
    )
    _frame_masks: dict[tuple[int, tuple[int, int]], tuple[Any, np.ndarray | None]] = field(
        default_factory=dict, init=False, repr=False,
    )
    # AUD-7: the plan's arrays derived once (the dark clipped for the Poisson
    # variance), shared with the pool workers as _plan_masks is; cleared at each
    # process() and at a submit() with nothing in flight, the boundaries where a
    # caller may change the plan's dark (Codex AUD-7 review F1).
    _plan_derived: dict[str, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False,
    )
    # S8: per-SCAN monitor warn-once state (shared with pool workers like
    # _plan_masks; set.add is GIL-atomic).  Session-owned so a dead monitor
    # warns again on the next scan and concurrent sessions don't cross-talk.
    _warned_monitor_keys: set[str] = field(
        default_factory=set, init=False, repr=False,
    )
    _products: dict[int, FrameReduction] = field(default_factory=dict, init=False, repr=False)
    _seen_idxs: set[int] = field(default_factory=set, init=False, repr=False)
    # H10-C1 §4.1: the DISTINCT labels whose top-level sink hook returned
    # successfully at least once — an identity set, not a post-sink counter.
    _written_labels: set[int] = field(default_factory=set, init=False, repr=False)
    _cancelled: bool = field(default=False, init=False, repr=False)
    _failure: BaseException | None = field(default=None, init=False, repr=False)
    _failure_during_sink_write: bool = field(default=False, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)
    _finished: bool = field(default=False, init=False, repr=False)
    _output_path: Path | None = field(default=None, init=False, repr=False)
    _freeze_policy: str | None = field(default=None, init=False, repr=False)
    _initial_incident_angle: float | None = field(default=None, init=False, repr=False)
    _gi_freeze_applied: bool = field(default=False, init=False, repr=False)
    _scan_frame_positions: dict[int, int] = field(
        default_factory=dict, init=False, repr=False,
    )
    # Streaming-mode machinery (execution="streaming"); unused when chunked.
    _inflight: Any = field(default=None, init=False, repr=False)
    _write_queue: Any = field(default=None, init=False, repr=False)
    _writer_thread: Any = field(default=None, init=False, repr=False)
    _writer_batch_size: int = field(default=1, init=False, repr=False)
    _stream_started: bool = field(default=False, init=False, repr=False)
    _submitted: int = field(default=0, init=False, repr=False)
    # §13.2.3: ATTEMPT-axis facts for the private cancellation diagnostic —
    # `_written_attempts` counts queue items whose top-level sink hook returned
    # successfully; `_dropped_attempts` counts queue items the writer recorded
    # as cancelled-before-completion.  Same axis as `_submitted`, counted
    # directly at their exact writer-loop branches — never derived by
    # subtracting the distinct-label completion total from the attempt total.
    _written_attempts: int = field(default=0, init=False, repr=False)
    _dropped_attempts: int = field(default=0, init=False, repr=False)
    _writer_ident: int | None = field(default=None, init=False, repr=False)
    # Phase 4a: cooperative pause.  pause() quiesces the writer at a frame
    # boundary and rejects further submit()/process() until resume().
    # pause/resume/submit are called from ONE orchestrating thread (drain's
    # contract); pause is never concurrent with submit.
    _paused: bool = field(default=False, init=False, repr=False)
    _state_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False,
    )
    _perf_quartiles_enabled: bool = field(
        default=False, init=False, repr=False,
    )
    _perf_compute_seconds: float = field(default=0.0, init=False, repr=False)
    _perf_compute_count: int = field(default=0, init=False, repr=False)
    _perf_compute_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False,
    )

    @property
    def _completed(self) -> int:
        """DERIVED completed-progress (§4.1): the number of DISTINCT labels
        whose top-level sink hook returned successfully at least once during
        the run.  There is no independently incremented post-sink counter — a
        re-fed label cannot inflate this and a later failed replacement cannot
        decrement it."""
        return len(self._written_labels)

    def _mark_cancelled(self) -> None:
        with self._state_lock:
            self._cancelled = True

    def _record_failure(self, exc: BaseException, *, sink_write: bool = False) -> None:
        with self._state_lock:
            if self._failure is None:
                self._failure = exc
                self._failure_during_sink_write = sink_write

    def _current_failure(self) -> BaseException | None:
        with self._state_lock:
            return self._failure

    def _is_sink_write_failure(self, error: BaseException) -> bool:
        with self._state_lock:
            return self._failure is error and self._failure_during_sink_write

    def _is_cancelled(self) -> bool:
        with self._state_lock:
            return self._cancelled or _cancel_requested(self.cancel_token)

    def _terminal_state(self) -> tuple[bool, BaseException | None]:
        with self._state_lock:
            return (
                self._cancelled or _cancel_requested(self.cancel_token),
                self._failure,
            )

    @property
    def sink_terminal_safe(self) -> bool:
        """Whether no timed-out writer can still invoke the sink."""
        return self._writer_thread is None or not self._writer_thread.is_alive()

    def _start_workers(self) -> Any:
        """The pool this session builds: for a Standard series whose tables are large, the workers whose tables are
        already built under its own exact key (at least one), plus one per ``_FRAMES_PER_COLD_WORKER`` frames, within
        the grant (Codex N-770941b2 F4: never another key's tables). The key is the one its workers compute, from its
        plan mask and first image's shape; without one (a frame mask, a chi profile, an unsafe mask cache, a custom
        detector) it has no warm tables and no measured cost, so the detector's size decides. GI, energy steps (each
        worker's private integrator changes with its frame's wavelength, so stepped energies rebuild per frame and
        every worker shortens the series) and a Live scan's growing series (its first poll's frames say nothing of its
        length) keep the grant (Claude cloud review of 4c28033b, findings 1-2); nothing is built or read to decide."""
        granted, reuse = self.executor, self._integrators.reuse
        if (reuse is None or type(granted) is not int or granted <= 1 or self.plan.gi is not None or self.growing
                or self._integrators._frame_wavelengths is not None or not self.scan.frames):
            return granted
        image = getattr(self.scan.frames[0], "image", None)
        if image is None or np.ndim(image) < 2:
            return granted
        shape = (int(np.shape(image)[0]), int(np.shape(image)[1]))
        key = self._standard_reuse_key(shape, self.scan.frames[0])
        warm, table_bytes = (0, 0) if key is None else reuse.idle_for(key)
        workers = _series_workers(
            granted, len(self.scan), warm, table_bytes, shape[0] * shape[1],
            remaining=self.remaining_frames,
        )
        if workers != granted:
            logger.debug("[AUTO-WORKERS] %s: %d of %d workers (%d frames, %d with built tables, %s B tables)",
                         self.scan.name, workers, granted, len(self.scan), warm, table_bytes or "unmeasured")
        return workers

    def _standard_reuse_key(self, shape: tuple[int, int], frame: Any) -> tuple[Any, ...] | None:
        """The exact key this series' workers keep their integrators under, as ``_reduce_frame`` binds a run-constant
        mask and the provider keys it, or None when its frames would not take a reused integrator."""
        plan = self.plan
        if (getattr(frame, "mask", None) is not None or standard_chi_profile(plan)
                or any(item is not None and "safe" in item.extra and item.extra["safe"] is not True
                       for item in (plan.integration_1d, plan.integration_2d))):
            return None
        provider = self._integrators
        try:
            if provider.ai is None or not _stock_pyfai_detector_mask_semantics(provider.ai, shape):
                return None
            run_mask = _cached_mask_for_shape(plan.mask, shape, "ReductionPlan.mask", self._plan_masks)
            with _PYFAI_COLD_GEOMETRY_LOCK:
                return provider._reuse_key(run_mask, shape)
        except MemoryError:
            raise
        except Exception:  # the frame path reports it, as before; here it only leaves the detector's size to decide
            return None

    def _fit_integrator_reuse(self) -> None:
        """Bound the Run's idle integrators by this session's granted workers, before any worker borrows one."""
        reuse = self._integrators.reuse
        if reuse is not None and self._owns_worker and self._worker is not None:
            reuse.fit(getattr(self._worker, "_max_workers", None) or 1)

    def _shutdown_worker(self, *, wait: bool = True) -> None:
        if self._owns_worker and self._worker is not None:
            _admission_trace("pool_shutdown_enter", wait=wait, owned=True)
            self._worker.shutdown(wait=wait, cancel_futures=True)
            _admission_trace("pool_shutdown_exit", owned=True)
        self._worker = None

    def _rollback_construction(self, primary: BaseException) -> None:
        self._record_failure(primary)
        try:
            if self._started:
                self.finish(raise_on_failure=False)
        finally:
            self._shutdown_worker()
            self._finished = True

    def __post_init__(self) -> None:
        self._perf_quartiles_enabled = (
            os.environ.get("XDART_PERF_QUARTILES", "").strip() == "1"
        )
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0; got {self.chunk_size}")
        self.plan = _snapshot_plan_mask(self.plan)
        self.scan = _coerce_to_scan(self.source)
        if self.plan.gi is not None:
            if self.scan.poni is None:
                raise ValueError("GI reduction requires scan.poni.")
            if self.scan.integrator is not None:
                _validate_poni_integrator_identity(
                    self.scan.poni,
                    self.scan.integrator,
                )
        self._sink = _coerce_sink(self.sink)
        if self.cancel_token is None:
            self.cancel_token = CancelToken()
        else:
            _cancel_requested(self.cancel_token)
        self._freeze_policy = _normalize_gi_freeze_mode(self.gi_freeze_mode)
        self._output_path = _sink_path(self._sink) or (
            self.scan.output_path if isinstance(self.scan.output_path, Path) else None
        )
        self._scan_frame_positions = {
            int(frame.index): pos for pos, frame in enumerate(self.scan.frames)
        }

        ai = None
        fi = None
        if self.plan.gi is not None:
            # A strict detector-calibration-backed AI carries configuration,
            # sensor, and parallax state that the flat PONI cannot reconstruct.
            ai = self.scan.integrator
            self._initial_incident_angle = _resolve_gi_incident_angle(
                self.scan.frames[0] if self.scan.frames else None,
                self.plan.gi,
            )
            fi = _accepted_reintegrate_fi(self.scan)
            if self._freeze_policy in {"first_frame", "scout_union"}:
                self._apply_gi_freeze(self._freeze_policy)
                _gi_freeze_check(self._freeze_stop)  # a Stop during the last calculation: no worker, no writer
        else:
            ai = self.scan.integrator
            if ai is None and self.scan.poni is None:
                raise ValueError("Reduction requires scan.integrator or scan.poni.")
            self.plan = _freeze_energy_scan_q_grid(self.plan, ai, self.scan.poni)

        self._integrators = _ReductionIntegratorProvider(
            scan=self.scan,
            plan=self.plan,
            ai=ai,
            fi=fi,
            initial_incident_angle=self._initial_incident_angle,
            support=_support_capture(self.angular_support),
            # only a session that owns (and so joins) its worker pool can hand integrators back
            reuse=self.integrator_reuse if _owns_its_pool(self.executor, self.execution) else None,
        )
        self.integrator_provider_builds = 1
        # Validate BEFORE acquiring resources: sink.begin() opens an h5 handle
        # (atomic NexusSink also creates its hidden .tmp) and _coerce_executor
        # may build an owned pool — a ValueError after those leaks both, with
        # no abort path that ever cleans the orphaned tmp.
        if self.execution not in ("chunked", "streaming"):
            raise ValueError(
                f"execution must be 'chunked' or 'streaming'; got {self.execution!r}"
            )
        if self.batch_settlement_authority_cb is not None:
            if not callable(self.batch_settlement_authority_cb):
                raise TypeError("batch settlement authority must be callable")
            if self.execution != "streaming":
                raise ValueError(
                    "batch settlement authority requires streaming execution"
                )
            if self.accept_cb is None:
                raise ValueError(
                    "batch settlement authority requires exact accepted attempts"
                )
        try:
            self._worker, self._owns_worker = _coerce_executor(self._start_workers())
            self._fit_integrator_reuse()
            self._sink.begin(self.scan, self.plan)
            self._bind_angular_support()
            self._started = True
            _emit(self.progress_cb, self.scan.name, "start", None, 0, len(self.scan))
            if self.execution == "streaming":
                self._init_streaming()
        except BaseException as primary:
            try:
                self._rollback_construction(primary)
            except BaseException as cleanup:
                raise primary from cleanup
            raise

    def _bind_angular_support(self) -> None:
        """Contract B (COVERAGE-SUPPORT-20261013): an output keeps the “Record angular coverage” choice it was
        created with. The sink reports the choice its output recorded; the Run adopts it, else its own request,
        before any frame is reduced, and binds the result to the sink (off: one marker, nothing per frame)."""
        if self.angular_support is False:  # Average never captures support
            return
        from dataclasses import replace as _replace
        from xrd_tools.analysis.angular_support import AngularSupportPolicy
        requested = AngularSupportPolicy() if self.angular_support is None else self.angular_support
        recorded = getattr(self._sink, "recorded_angular_support", None)
        effective = requested if recorded is None else _replace(requested, enabled=recorded == "on")
        if effective.enabled is not requested.enabled:
            self._integrators.support = _support_capture(effective)
        self.recorded_angular_support, self.effective_angular_support = recorded, effective
        bind = getattr(self._sink, "bind_angular_support", None)
        if callable(bind):
            bind(effective.enabled)

    def __enter__(self) -> ReductionSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            # A body exception is already propagating — finish for cleanup but
            # do NOT raise (that would mask the original exception).
            self._record_failure(exc)
            self.finish(raise_on_failure=False)
        else:
            # Body succeeded; surface a swallowed write/sink failure (fail-loud)
            # so even a bare ``with ReductionSession(...) as s: s.process()``
            # can't silently report success on a failed write.
            self.finish()

    @property
    def frames(self) -> dict[int, FrameReduction]:
        """Completed frame reductions accumulated so far."""

        return self._products

    def perf_snapshot(self) -> dict[str, float]:
        """Return aggregate worker compute timing without per-frame history."""
        if not self._perf_quartiles_enabled:
            return {}
        with self._perf_compute_lock:
            return {
                "reducer_compute": float(self._perf_compute_seconds),
                "reducer_compute_count": float(self._perf_compute_count),
            }

    def release_products(self, indices) -> None:
        """Drop retained :class:`FrameReduction` objects for *indices*.

        For persistent chunked sessions whose caller harvests each chunk's
        results from :attr:`frames` (the serial/true-live per-frame pattern):
        without releasing, a session reused across a long watch run retains
        every frame's products — the same unbounded growth that
        ``retain_products=False`` solves for sink-driven streaming.  Replace /
        re-feed detection is unaffected (``_seen_idxs`` is kept), so a
        released-then-re-fed index still counts as a replace, not a new
        completion."""
        for idx in indices:
            self._products.pop(int(idx), None)

    def process(
        self,
        frames_or_chunk: Iterable[Frame] | tuple[Any, Iterable[int]] | None = None,
        images: Iterable[np.ndarray | None] | None = None,
    ) -> None:
        """Reduce the next frames/chunk.

        With no argument, the session streams its original source using
        ``chunk_size``.  Supplying frames (and optional image arrays) lets a GUI
        feed newly-acquired chunks while preserving this session's executor,
        integrators, sinks, and progress accounting.
        """

        if self.execution == "streaming":
            raise RuntimeError(
                "execution='streaming' uses submit(); process() is chunked-only"
            )
        if self._finished:
            raise RuntimeError("ReductionSession.process called after finish().")
        # the plan's dark may have changed since the last call: derive again (AUD-7 F1)
        self._plan_derived.clear()
        if self._paused:
            raise RuntimeError(
                "ReductionSession.process called while paused; call resume() first"
            )
        if self._is_cancelled():
            self._mark_cancelled()
            return

        try:
            if frames_or_chunk is None:
                for chunk, chunk_images in _iter_reduction_chunks(
                    self.source, self.scan, self.chunk_size, self.plan,
                ):
                    self._process_chunk(chunk, chunk_images)
                    if self._is_cancelled():
                        break
                return

            chunk, chunk_images = self._normalize_process_input(frames_or_chunk, images)
            self._register_process_frames(chunk)
            self._process_chunk(chunk, chunk_images)
        except BaseException as exc:
            self._record_failure(exc)
            raise

    def _init_streaming(self) -> None:
        """Set up the bounded in-flight window + single writer thread.

        Reuses the persistent pool (``self._worker``) and the per-thread
        integrator provider; only adds one identity-membership capacity owner,
        a FIFO queue, and one consumer thread.  Called once from ``__post_init__``
        AFTER the executor + integrators + GI freeze are in place, so the freeze
        (which needs first+last frames) is fixed before any frame is submitted.
        """
        if self._worker is None:
            # Streaming needs a real pool; build a default owned one when the
            # caller passed executor=None/False.  MEM-3: cap it at the RAM-aware
            # throughput knee (~4) instead of Python's ``min(32, cpu+4)`` default
            # — each worker deep-copies the integrator, so an unbounded default
            # pool duplicated the geometry ~20x for no throughput gain.
            from xrd_tools.core import reduction_worker_cap
            self._worker = ThreadPoolExecutor(max_workers=reduction_worker_cap())
            self._owns_worker = True
            self._fit_integrator_reuse()
        n_workers = getattr(self._worker, "_max_workers", None) or 4
        bound = (
            self.inflight_max
            if self.inflight_max and self.inflight_max > 0
            else max(2, 2 * n_workers)
        )
        self.inflight_max = bound
        self._writer_batch_size = min(_sink_writer_batch_size(self._sink), bound)
        self._inflight = _InFlightWindow(bound)
        self._write_queue = queue.Queue()
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name=f"reduction-writer-{self.scan.name}",
            daemon=True,
        )
        self._writer_thread.start()
        self._stream_started = True

    def submit(self, frame: Frame, image: np.ndarray | None = None) -> bool:
        """Stream one frame into the pool immediately (execution="streaming").

        Blocks when ``inflight_max`` frames are already in flight (bounded
        memory), then dispatches integration to the persistent pool and hands
        the ``(frame, future)`` to the single writer thread, which writes it to
        the sink by frame index once it completes.  Out-of-order completion is
        fine — the sink/writer is index-addressed.

        Returns ``True`` when the frame was ACCEPTED (registered in the scan
        inventory, dispatched to the pool, and handed to the writer); ``False``
        when it was DROPPED without being submitted because the session was
        cancelled, or the writer died, while waiting for a worker slot.  A
        dropped frame is NOT registered and does NOT advance ``frames_submitted``
        — so a Stop racing a ``submit`` can't leave a phantom frame the caller
        believes was processed (the accepted-vs-cancelled state leak).  The drop
        paths RETURN (never raise) so they don't escape the caller's ``run()``
        loop and tear the QThread down (the GIFreezeError trap); caller-contract
        violations (after ``finish()``, after a recorded failure, while paused)
        still RAISE.  An acceptance-admission failure (``accept_cb`` raising)
        also RAISES loudly: pre-proof facts roll back; published acceptance is
        final and wakes under cancellation.

        One frame is ONE publication transaction owned by a single private
        ticket (§18.2).  The work is dispatched first, but the ticket keeps it
        — and the writer — gated until this call publishes the item's one
        decision, and the authority runs only once a Future exists, the same
        PENDING ticket is queued and the inventory is staged, so acceptance
        stays exactly where §4.1 froze it.  Every failure before the authority
        publishes rejects that ticket with no Future method or public effect;
        inventory, submitted count and membership restore.  Afterwards an
        interrupt fails/cancels and completes the SAME immutable receipt wake.
        ``accept_cb(frame, publish_acceptance)`` must publish and return the
        same positive exact int.  Called from one orchestrating thread
        (as are ``pause``/``resume``); a streaming executor must be
        asynchronous — ``submit()`` returns before the callable needs its
        decision."""
        if self.execution != "streaming":
            raise RuntimeError("submit() requires execution='streaming'")
        if self._finished:
            raise RuntimeError("ReductionSession.submit called after finish().")
        failure = self._current_failure()
        if failure is not None:
            raise failure
        if self._paused:
            raise RuntimeError(
                "ReductionSession.submit called while paused; call resume() first"
            )
        if self._is_cancelled():
            self._mark_cancelled()
            return False
        label = int(frame.index)
        ticket = _StreamPublication(frame)
        if self._inflight.idle():
            # nothing in flight, so no worker reads the derived arrays: the plan's
            # dark may have changed since the last frame (AUD-7 F1)
            self._plan_derived.clear()
        try:
            while not self._inflight.try_acquire(ticket, 0.1):
                if self._is_cancelled():
                    self._mark_cancelled()
                    return False
                if (self._writer_thread is not None
                        and not self._writer_thread.is_alive()):
                    self._record_failure(RuntimeError(
                        "ReductionSession writer thread died; run cannot proceed"
                    ))
                    self._mark_cancelled()
                    return False
            if self._is_cancelled():
                self._mark_cancelled()
                self._inflight.release(ticket)
                return False
            _admission_trace("permit_acquired", label=label)
            ticket.future = self._worker.submit(
                self._ticketed_stream_reduce, ticket, image)
            _admission_trace("future_bound", label=label)
            self._write_queue.put(ticket)
            _admission_trace("queue_published", label=label)
            self._stage_publication(ticket)
            _admission_trace("inventory_staged", label=label)
            self._emit_accepted(frame, ticket.store_accepted)
            receipt = ticket.decision
            if receipt is None or receipt[0] == _TICKET_REJECTED:
                raise RuntimeError(
                    "acceptance authority returned without an ACCEPTED receipt")
            ticket.complete_wake()
        except BaseException as exc:
            receipt = ticket.decision
            if receipt is not None and receipt[0] == _TICKET_ACCEPTED:
                self._record_failure(exc)
                self._mark_cancelled()
                _request_cancel(self.cancel_token)
                ticket.complete_wake()
            else:
                self._reject_publication(ticket, exc, label)
            raise
        return True

    def _reject_publication(self, ticket: _StreamPublication,
                            exc: BaseException, label: int) -> None:
        """Undo one UNACCEPTED submission, invariant-first (§18.3).

        Ordered so the run's lifecycle is consistent before anything that can
        raise on its own: publish the shared REJECTED decision (waking a worker
        or writer parked on it), restore the staged inventory/submitted facts
        exactly, make the original the run's sticky failure and cancel, remove
        capacity membership exactly once — and only THEN write the diagnostic.  Trace
        I/O may therefore change WHICH exception reaches the caller (an
        interrupt supersedes the stored original), not what the run recorded."""
        ticket.reject_and_wake()
        undo = ticket.take_rejection_undo()
        if undo is not None:
            undo()
        self._record_failure(exc)
        self._mark_cancelled()
        self._inflight.release(ticket)
        _admission_trace("submit_rejected", label=label, error=exc)

    def _stage_publication(self, ticket: _StreamPublication) -> None:
        """Stage this item's reversible facts — the private submitted-attempt
        count and the scan inventory — arming the EXACT undo on the ticket
        BEFORE any mutation, so even a staging failure landing mid-mutation
        restores frame order, ``_frame_by_index``, the position map, prior
        object identity and the submitted count.  Registration goes through the
        same :meth:`_register_process_frames` the chunked path uses, so fresh
        and replacement semantics cannot drift; only an out-of-order fresh
        label (the one re-sorting case) pays an O(n) snapshot.  ``submit`` runs
        on one orchestrating thread, so absolute restores are exact."""
        frame = ticket.frame
        frames = self.scan.frames
        positions = self._scan_frame_positions
        by_index = self.scan._frame_by_index
        idx = int(frame.index)
        pos = positions.get(idx)
        prior_frame = frames[pos] if pos is not None else None
        had_entry = idx in by_index
        prior_entry = by_index.get(idx)
        prior_submitted = self._submitted
        resort = (list(frames), dict(positions)) if (
            pos is None and frames and idx < int(frames[-1].index)) else None

        def _undo() -> None:                    # armed BEFORE any mutation
            self._submitted = prior_submitted
            if resort is not None:              # staging rebuilt the ordering
                frames[:] = resort[0]
                positions.clear()
                positions.update(resort[1])
            elif pos is None:                   # appended in order
                if frames and frames[-1] is frame:
                    frames.pop()
                positions.pop(idx, None)
            else:                               # replaced in place
                frames[pos] = prior_frame
            if had_entry:
                by_index[idx] = prior_entry
            else:
                by_index.pop(idx, None)

        ticket.unstage = _undo
        self._submitted += 1
        self._register_process_frames([frame])

    def _ticketed_stream_reduce(self, ticket: _StreamPublication,
                                image: np.ndarray | None):
        """The dispatched worker callable (§18.2): observe this item's ONE
        publication decision, then run the unchanged :meth:`_stream_reduce`.
        A REJECTED item exits here — before reduction, ``worker_process``
        prep or any public effect — including when a hostile executor scheduled
        it and then failed the caller's ``submit``."""
        label = int(ticket.frame.index)
        _admission_trace("submitted_callable_entered", label=label)
        state, _attempt = ticket.await_decision()
        if state == _TICKET_REJECTED:
            _admission_trace("callable_unaccepted", label=label, state=state)
            raise _ReductionCancelled(
                f"frame {label} was never admitted; reduction not started"
            )
        _admission_trace("ticket_accepted", label=label)
        return self._stream_reduce(ticket.frame, image)

    def _stream_reduce(self, frame: Frame, image: np.ndarray | None):
        """Worker-thread task: integrate, then run the sink's per-frame
        ``worker_process`` hook (if any) so expensive per-frame prep — e.g.
        xdart's thumbnail + raw-free — happens in PARALLEL across the pool
        rather than serially on the single writer thread.  The writer then only
        does the index-addressed HDF5 write.  Cancellation/errors from the
        REDUCTION propagate through the future to the writer loop unchanged.

        Returns ``(reduction, prep_error)``.  A ``worker_process`` failure
        happens AFTER a valid typed result exists, so it is carried back beside
        that result instead of destroying it: the writer still reports the
        typed COMPLETED outcome with its exact produced modes, then records the
        prep failure on the fail-loud run path and writes nothing.
        """
        label = int(frame.index)
        worker_process = getattr(self._sink, "worker_process", None)
        has_worker_process = callable(worker_process)
        _admission_trace("reduction_begin", label=label)
        compute_started = (
            time.perf_counter() if self._perf_quartiles_enabled else 0.0
        )
        try:
            reduction = _reduce_frame(
                frame, image, self.plan, self._integrators, self._plan_masks,
                self._frame_masks,
                self.cancel_token, self._warned_monitor_keys,
                plan_derived=self._plan_derived,
                include_corrected_image=(
                    has_worker_process
                    and _worker_process_requires_corrected_image(self._sink)
                ),
                include_worker_thumbnail_prep=has_worker_process,
                strict=self.strict,
            )
        finally:
            if self._perf_quartiles_enabled:
                elapsed = max(0.0, time.perf_counter() - compute_started)
                with self._perf_compute_lock:
                    self._perf_compute_seconds += elapsed
                    self._perf_compute_count += 1
        _admission_trace("reduction_end", label=label)
        prep_error: BaseException | None = None
        try:
            if has_worker_process:
                _admission_trace("worker_process_begin", label=label)
                worker_process(frame, reduction)
                _admission_trace("worker_process_end", label=label)
        except BaseException as exc:
            prep_error = exc
        finally:
            reduction.corrected_image = None
            reduction._worker_thumbnail_prep = None
        return reduction, prep_error

    def _emit_accepted(self, frame: Frame, publish_acceptance:
                       Callable[[int | None], None]) -> int | None:
        """Run the two-argument authority: publish/return one positive exact
        int; no callback is raw ``ACCEPTED(None)`` or retried."""
        cb = self.accept_cb
        if cb is None:
            publish_acceptance(None)
            return None
        published: object = _MISSING

        def _publish(attempt: int) -> None:
            nonlocal published
            _require_positive_exact_int(attempt, "published attempt")
            publish_acceptance(attempt)
            published = attempt

        attempt = cb(frame, _publish)
        _require_positive_exact_int(attempt, "returned attempt")
        if published is _MISSING:
            raise RuntimeError("acceptance authority returned without a receipt")
        if attempt != published:
            raise RuntimeError(f"published {published!r}, returned {attempt!r}")
        return attempt

    def _emit_outcome(self, frame_index: int, outcome: FrameOutcome, *,
                      replacing: bool, reduction: FrameReduction | None = None,
                      error: str | None = None,
                      attempt: int | None = None) -> None:
        """Deliver one :class:`FrameOutcomeReceipt` to ``outcome_cb`` (writer
        thread).  A listener exception is caught + logged — it must never
        escape the writer loop (T0-7/S1)."""
        receipt = FrameOutcomeReceipt(
            frame_index=int(frame_index),
            outcome=outcome,
            replacing=bool(replacing),
            produced_1d=getattr(reduction, "result_1d", None) is not None,
            produced_2d=getattr(reduction, "result_2d", None) is not None,
            error=error,
            attempt=attempt,
            produced_extra_2d=tuple(
                getattr(reduction, "extra_results_2d", None) or ()
            ),
        )
        authority = self.outcome_authority_cb
        if authority is not None:
            authority(receipt)
        cb = self.outcome_cb
        if cb is None:
            return
        try:
            cb(receipt)
        except Exception:
            logger.exception("ReductionSession outcome_cb listener raised")

    def _resolve_writer_ticket(self, ticket: "_StreamPublication") -> tuple:
        idx = int(ticket.frame.index)
        state, attempt = ticket.await_decision()
        if state == _TICKET_REJECTED:
            return "rejected", ticket, attempt, None, None
        _admission_trace("writer_item_dequeued", label=idx, attempt=attempt)
        try:
            reduction, prep_error = ticket.future.result()
        except _ReductionCancelled as exc:
            return "cancelled", ticket, attempt, None, exc
        except BaseException as exc:
            return "failed", ticket, attempt, None, exc
        if prep_error is not None:
            return "prep_failed", ticket, attempt, reduction, prep_error
        return "ready", ticket, attempt, reduction, None

    def _settle_writer_barrier(self, resolved: tuple) -> None:
        kind, ticket, attempt, reduction, error = resolved
        frame, idx = ticket.frame, int(ticket.frame.index)
        replacing = idx in self._seen_idxs
        try:
            if kind == "rejected":
                _admission_trace("writer_dropped_unaccepted", label=idx)
                return
            if kind == "cancelled":
                self._dropped_attempts += 1
                outcome = FrameOutcome.CANCELLED_BEFORE_COMPLETION
            else:
                outcome = FrameOutcome.FAILED if kind == "failed" else FrameOutcome.COMPLETED
            emitted = True
            try:
                self._emit_outcome(
                    idx, outcome, replacing=replacing, reduction=reduction,
                    error=(f"{type(error).__name__}: {error}"
                           if kind == "failed" else None), attempt=attempt)
            except BaseException as exc:
                emitted = False
                self._record_failure(exc)
            if kind == "cancelled":
                self._mark_cancelled()
            elif kind == "failed" or (kind == "prep_failed" and emitted):
                self._record_failure(error)
            if self.clear_frame_images:
                frame.image = None; frame.point_variance = None
                frame.background = None
        finally:
            self._complete_stream_publication(ticket)

    def _settle_writer_batch(self, batch: tuple[tuple, ...]) -> None:
        outcomes_ok = True
        for ticket, attempt, reduction, replacing in batch:
            frame = ticket.frame
            try:
                self._emit_outcome(
                    int(frame.index), FrameOutcome.COMPLETED,
                    replacing=replacing, reduction=reduction, attempt=attempt)
            except BaseException as exc:
                self._record_failure(exc)
                outcomes_ok = False
                if self.clear_frame_images:
                    frame.image = None; frame.point_variance = None
                    frame.background = None
        try:
            if not outcomes_ok:
                return
            items = tuple((item[0].frame, item[2]) for item in batch)
            try:
                if batch[0][3]:
                    _emit_sink_replace(self._sink, *items[0])
                elif self._writer_batch_size == 1:
                    self._sink.write(*items[0])
                else:
                    _emit_sink_write_batch(self._sink, items)
            except BaseException as exc:
                self._record_failure(exc, sink_write=True)
                return
            batch_settled = True
            for ticket, attempt, reduction, _replacing in batch:
                frame = ticket.frame
                idx = int(frame.index)
                try:
                    self._seen_idxs.add(idx)
                    if self.retain_products:
                        self._products[idx] = reduction
                    if self.written_authority_cb is not None:
                        self.written_authority_cb(frame, reduction, attempt)
                    settle = getattr(
                        self._sink, "_settle_deferred_publication_drops", None,
                    )
                    if callable(settle):
                        settle(frame, reduction)
                    self._written_labels.add(idx)
                    self._written_attempts += 1
                    post_write = getattr(self._sink, "_post_write", None)
                    if callable(post_write):
                        post_write(frame, reduction)
                except BaseException as exc:
                    self._record_failure(exc)
                    batch_settled = False
                else:
                    try:
                        _emit(self.progress_cb, self.scan.name, "write",
                              frame.index, self._completed, len(self.scan))
                        if self.clear_frame_images:
                            frame.image = None; frame.point_variance = None
                            frame.background = None
                            _clear_source_frame_image(self.source, frame.index)
                    except BaseException as exc:
                        self._record_failure(exc)
                        batch_settled = False
            count_authority = self.batch_settled_authority_cb
            if batch_settled and count_authority is not None:
                try:
                    count_authority(len(batch))
                except BaseException as exc:
                    self._record_failure(exc)
                    batch_settled = False
            receipt_authority = self.batch_settlement_authority_cb
            if (
                batch_settled
                and receipt_authority is not None
                and self._current_failure() is None
            ):
                try:
                    receipt_authority(WriterBatchSettlementReceipt(tuple(
                        WriterBatchItemIdentity(
                            frame_index=int(ticket.frame.index),
                            ledger_attempt=attempt,
                        )
                        for ticket, attempt, _reduction, _replacing in batch
                    )))
                except BaseException as exc:
                    self._record_failure(exc)
                    batch_settled = False
        finally:
            for ticket, _attempt, _reduction, _replacing in batch:
                self._complete_stream_publication(ticket)

    def _writer_loop(self) -> None:
        """Drain queued tickets on the single existing writer lane."""
        self._writer_ident = threading.get_ident()
        pending_ticket = None
        pending_resolved = None
        while True:
            if pending_resolved is not None:
                resolved, pending_resolved = pending_resolved, None
            else:
                item = pending_ticket or self._write_queue.get()
                pending_ticket = None
                if item is _STREAM_SENTINEL:
                    _admission_trace("writer_sentinel_exit")
                    self._write_queue.task_done()
                    break
                resolved = self._resolve_writer_ticket(item)
            if resolved[0] != "ready":
                self._settle_writer_barrier(resolved)
                continue
            _kind, ticket, attempt, reduction, _error = resolved
            idx = int(ticket.frame.index)
            replacing = idx in self._seen_idxs
            if replacing:
                self._settle_writer_batch(((ticket, attempt, reduction, True),))
                continue
            batch = [(ticket, attempt, reduction, False)]
            batch_labels = {idx}
            stop_after_batch = False
            while len(batch) < self._writer_batch_size:
                try:
                    item = self._write_queue.get_nowait()
                except queue.Empty:
                    break
                if item is _STREAM_SENTINEL:
                    stop_after_batch = True
                    break
                next_idx = int(item.frame.index)
                if (item.decision is None or next_idx in self._seen_idxs or
                        next_idx in batch_labels):
                    pending_ticket = item
                    break
                candidate = self._resolve_writer_ticket(item)
                if candidate[0] != "ready":
                    pending_resolved = candidate
                    break
                _, next_ticket, next_attempt, next_reduction, _ = candidate
                batch.append((next_ticket, next_attempt, next_reduction, False))
                batch_labels.add(next_idx)
            self._settle_writer_batch(tuple(batch))
            if stop_after_batch:
                _admission_trace("writer_sentinel_exit")
                self._write_queue.task_done()
                break

    def _complete_stream_publication(self, ticket: _StreamPublication) -> None:
        try:
            try:
                self._inflight.release(ticket)
            except BaseException as exc:
                self._record_failure(exc)
        finally:
            self._write_queue.task_done()

    def drain(self, timeout: float | None = None, poll: float = 0.05) -> bool:
        """Block until every SUBMITTED frame has been written, WITHOUT closing
        the session (non-terminal — unlike :meth:`finish`).  Returns ``True`` if
        the writer fully drained, ``False`` if it timed out / was cancelled.

        For ``execution="streaming"`` this waits on the writer queue: the writer
        thread calls ``task_done()`` for every item (both the per-frame
        ``finally`` and the sentinel branch in :meth:`_writer_loop`), so this
        returns once the in-flight window has fully drained and the sink has
        written each completed frame — yet the writer thread keeps idling on
        ``_write_queue.get()`` (no sentinel is pushed), so the session stays OPEN
        and :meth:`submit` works unchanged afterward.

        This is what lets a caller quiesce the writer at a frame boundary (e.g. a
        GUI Pause: drain, flush the sink to disk, browse, then resume submitting)
        without the terminal teardown :meth:`finish` performs.  A per-frame
        failure recorded during the drain still surfaces at the eventual
        :meth:`finish` (fail-loud preserved).  No-op (returns ``True``) for
        chunked execution and before the stream starts.

        ``timeout`` BOUNDS the wait: a single in-flight worker that never returns
        (a stalled detector/NFS read or a runaway pyFAI call — a running
        ``ThreadPoolExecutor`` future can't be cancelled) would otherwise hang the
        caller forever.  With ``timeout=None`` (the default, used by terminal
        teardown) this is the original unbounded ``join()``.  With a timeout it
        polls ``unfinished_tasks`` under the queue's own condition and ALSO bails
        early once ``cancel_token`` trips (Stop/close), so a paused-then-stopped
        run can break out promptly instead of stranding the thread.
        """
        if not (self.execution == "streaming" and self._stream_started
                and self._write_queue is not None):
            return True
        q = self._write_queue
        if timeout is None:
            q.join()
            return True
        deadline = time.monotonic() + timeout
        while True:
            with q.all_tasks_done:          # the same condition join() waits on
                if q.unfinished_tasks == 0:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0 or _cancel_requested(self.cancel_token):
                    return False
                q.all_tasks_done.wait(min(poll, remaining))

    def pause(self, timeout: float | None = None) -> bool:
        """Quiesce the writer at a frame boundary; reject submits until resume.

        Phase 4a — the pause-safe guarantee the GUI's ``_enter_pause`` hand-
        rolls today: sets :attr:`is_paused`, then :meth:`drain`\\ s the in-flight
        window so the single writer thread is provably idle (streaming).  The
        caller may then flush its sink / browse without racing a write.

        Returns whether the writer fully quiesced within ``timeout`` (``True``),
        or timed out / was cancelled (``False`` — unflushed frames remain and
        flush on :meth:`resume`/:meth:`finish`; RS-1 tolerance preserved).
        Idempotent; a no-op returning ``True`` once finished or cancelled (a
        cancelled session is never marked paused).  Chunked execution has no
        in-flight window, so this only sets the flag (drain is a no-op).

        Called from the SAME thread as :meth:`submit` (cooperative; never
        concurrent with it)."""
        if self._finished or self._is_cancelled():
            return True
        self._paused = True
        return self.drain(timeout=timeout)

    def resume(self) -> None:
        """Re-allow :meth:`submit` / :meth:`process` after :meth:`pause`.

        No-op if not paused or already finished."""
        if not self._finished:
            self._paused = False

    @property
    def is_paused(self) -> bool:
        """True iff paused and not yet finished."""
        return self._paused and not self._finished

    @property
    def is_running(self) -> bool:
        """True iff the session is active — begun (the sink is open) and not
        finished/cancelled.  ``_started`` is set at construction for both
        execution modes, so this reads as running across chunked and
        streaming runs (the GUI run-state seam, Phase 4d)."""
        return (self._started
                and not (self._finished or self._is_cancelled()))

    def finish(self, raise_on_failure: bool = True,
               join_timeout: float | None = None) -> ReductionResult:
        """Drain, flush the sink, and return the :class:`ReductionResult`.

        By default this is FAIL-LOUD: if any frame reduction or sink write
        failed (``self._failure``), ``finish`` re-raises that original exception
        (preserving its traceback) AFTER the result is built and the sink is
        aborted/closed — so a data-writing run can never silently report success
        (the failure info is still available on ``self.result`` / the return
        value of a ``raise_on_failure=False`` call).  Pass
        ``raise_on_failure=False`` to inspect ``result.failed`` and tolerate
        partial failures instead (e.g. cleanup paths that are already handling an
        exception, or freeze-only sessions with no write sink).

        ``join_timeout`` bounds the writer-thread join for streaming sessions.
        ``None`` (default) is unbounded — safe for normal runs where workers
        complete promptly.  GUI sessions should pass a finite timeout (e.g. 60 s)
        so a stalled NFS/pyFAI worker can't wedge Stop/close indefinitely; if the
        join times out, the cancel token is tripped, the result is marked failed,
        and a ``TimeoutError`` is recorded as the failure."""
        if self._finished and self.result is not None:
            # Idempotent: a re-call after a raised first finish() returns the
            # preserved (possibly failed) result rather than re-raising.
            return self.result

        _writer_timed_out = False
        if self.execution == "streaming" and self._stream_started:
            # No more submits: tell the writer to drain the queue and exit, then
            # join it so only completed frames are flushed (never a torn frame).
            self._write_queue.put(_STREAM_SENTINEL)
            if self._writer_thread is not None:
                _admission_trace("writer_join_begin", timeout=join_timeout)
                self._writer_thread.join(timeout=join_timeout)
                _admission_trace("writer_join_end",
                                 alive=self._writer_thread.is_alive())
                if self._writer_thread.is_alive():
                    # Writer is still alive after the timeout (a stalled worker
                    # held the future.result() call and the sentinel hasn't been
                    # processed).  Cancel any remaining in-flight work via the
                    # cancel token so the worker unblocks at its next check, and
                    # flag the result as failed so the caller gets a loud error
                    # rather than a silent hang.
                    _request_cancel(self.cancel_token)
                    self._mark_cancelled()
                    self._record_failure(TimeoutError(
                            f"ReductionSession.finish(): writer thread did not "
                            f"exit within {join_timeout}s; a worker may be "
                            f"stalled (stalled NFS read or runaway pyFAI call). "
                            f"Session result is incomplete."
                    ))
                    warnings.warn(
                        f"ReductionSession.finish(): writer join timed out after "
                        f"{join_timeout}s; session result is incomplete.",
                        RuntimeWarning, stacklevel=2,
                    )
                    # Do NOT null the thread handle — it is still alive and
                    # process-scoped; let the interpreter reap it on exit.
                    # Signal fast-exit to the cleanup below: the pool cannot be
                    # shut down with wait=True because its futures are still live.
                    _writer_timed_out = True
                else:
                    self._writer_thread = None

        cancelled, failure = self._terminal_state()
        self.result = ReductionResult(
            scan_name=self.scan.name,
            frames=self._products,
            n_processed=self._completed,
            cancelled=cancelled,
            output_path=self._output_path,
            failed=failure is not None,
            error=None if failure is None else str(failure),
        )
        # §13.2.3: the drop count is the DIRECT attempt-keyed tally from the
        # writer loop's cancelled-before-completion branch — never derived by
        # subtracting a distinct-label total from an attempt total (two
        # successful writes of one label would fabricate a "dropped" item).
        # All three logged quantities share the attempt axis.  Private
        # diagnostic only; public projections stay distinct-label facts.
        dropped = int(self._dropped_attempts)
        if cancelled and dropped:
            logger.debug(
                "cancelled: %d attempts submitted, %d written, %d dropped in-flight",
                self._submitted, self._written_attempts, dropped,
            )
        sink_finished = False
        try:
            if self._started:
                if _writer_timed_out:
                    # T0-5: a live writer may still call sink.write(); closing
                    # its HDF5 handle would race that write.  Leave the exact
                    # sink untouched and report its unfinalized data location.
                    data_loc = (getattr(self._sink, "_tmp_path", None)
                                or getattr(self._sink, "_active_path", None)
                                or getattr(self._sink, "path", None))
                    where = (f" Frames written so far are in {data_loc}"
                             " (un-finalized)." if data_loc else "")
                    warnings.warn(
                        "ReductionSession.finish(): writer join timed out — "
                        "skipping sink finish/abort (writer may still be "
                        f"writing); output for {self.scan.name!r} is left "
                        f"un-finalized.{where}",
                        RuntimeWarning, stacklevel=2,
                    )
                elif failure is None:
                    _admission_trace("sink_finish_begin")
                    self._sink.finish(self.result)
                    _admission_trace("sink_finish_end")
                else:
                    abort = getattr(self._sink, "abort", None)
                    if callable(abort):
                        _admission_trace("sink_abort_begin")
                        abort(self.result)
                        _admission_trace("sink_abort_end")
                    else:
                        _admission_trace("sink_finish_begin", on_failure=True)
                        self._sink.finish(self.result)
                        _admission_trace("sink_finish_end", on_failure=True)
            sink_finished = True
        finally:
            # A timed-out writer can own stalled futures; never re-hang here.
            joined = self._owns_worker and self._worker is not None and not _writer_timed_out
            try:
                self._shutdown_worker(wait=not _writer_timed_out)
            except BaseException:
                self._integrators.discard()
                raise
            self._finished = True
            if not sink_finished or not joined or self._current_failure() is not None:
                self._integrators.discard()
        if joined and self._current_failure() is None:
            # compute shutdown succeeded (every worker joined, nothing failed; publication may still fail later, which
            # stops the Run): the Run's next series may reuse their integrators
            self._integrators.give_back()

        _emit(
            self.progress_cb,
            self.scan.name,
            "finish",
            None,
            self._completed,
            len(self.scan),
        )
        # Fail-loud (rail 1+3): re-raise the ORIGINAL reduction/sink-write
        # exception so the real traceback survives (no generic wrapper).  The
        # result is already stored on self.result (rail 2) for retrieval.
        failure = self._current_failure()
        if raise_on_failure and failure is not None:
            raise failure
        return self.result

    def _apply_gi_freeze(self, freeze_policy: str) -> None:
        if self._gi_freeze_applied or self.plan.gi is None:
            return
        reuse = self.integrator_reuse if _owns_its_pool(self.executor, self.execution) else None
        if reuse is not None:
            reuse.fit(_planned_workers(self.executor))  # the grant bounds the store before the scout borrows
        self.plan = _apply_gi_freeze_policy(
            self.plan,
            self.scan,
            freeze_policy=freeze_policy,
            fi=_accepted_reintegrate_fi(self.scan),
            initial_incident_angle=self._initial_incident_angle,
            warned_monitor_keys=self._warned_monitor_keys,
            reuse=reuse,
            cancelled=self._freeze_stop,
        )
        self._gi_freeze_applied = True

    def _freeze_stop(self) -> bool:
        """Whether the caller's freeze Stop says the GI freeze should end (never the cancel token, whose callers
        translate their own cancelled outcome)."""
        stop = self.gi_freeze_cancelled
        return stop is not None and bool(stop())

    def _normalize_process_input(
        self,
        frames_or_chunk: Iterable[Frame] | tuple[Any, Iterable[int]],
        images: Iterable[np.ndarray | None] | None,
    ) -> tuple[list[Frame], list[np.ndarray | None]]:
        if isinstance(frames_or_chunk, tuple) and len(frames_or_chunk) == 2:
            chunk_images, labels = frames_or_chunk
            frame_by_index = {int(frame.index): frame for frame in self.scan.frames}
            chunk = [frame_by_index[int(label)] for label in labels]
            return chunk, _chunk_images_as_list(chunk_images, [int(label) for label in labels])

        chunk = list(frames_or_chunk)
        if images is None:
            return chunk, [None] * len(chunk)
        chunk_images = [None if image is None else np.asarray(image) for image in images]
        if len(chunk_images) != len(chunk):
            raise ValueError(
                f"got {len(chunk_images)} images for {len(chunk)} reduction frames"
            )
        return chunk, chunk_images

    def _register_process_frames(self, chunk: list[Frame]) -> None:
        """Keep the session scan inventory in sync with explicitly-fed chunks.

        GUI/live callers commonly open the session from the first available
        chunk, then feed later chunks as fresh ``Frame`` objects.  The reducer can
        compute those frames without registering them, but sinks, scan metadata,
        progress totals, and future replay/debug hooks need the session's scan to
        describe the whole run.  This is O(new frames) for ordered acquisition and
        only sorts when callers feed out-of-order labels.
        """

        if not chunk:
            return

        frames = self.scan.frames
        positions = self._scan_frame_positions
        last_index = int(frames[-1].index) if frames else None
        needs_sort = False

        for frame in chunk:
            idx = int(frame.index)
            pos = positions.get(idx)
            if pos is None:
                positions[idx] = len(frames)
                frames.append(frame)
                self.scan._frame_by_index[idx] = frame
                if last_index is not None and idx < last_index:
                    needs_sort = True
                last_index = idx
                continue

            # Replace the frame object for this label with the caller's latest
            # explicit frame.  xdart builds a fresh headless Frame for the chunk
            # it feeds, so identity equality is not expected even for the first
            # chunk used to open the session.
            frames[pos] = frame
            self.scan._frame_by_index[idx] = frame

        if needs_sort:
            frames.sort(key=lambda item: int(item.index))
            positions.clear()
            positions.update({int(frame.index): pos for pos, frame in enumerate(frames)})

    def _process_chunk(
        self,
        chunk: list[Frame],
        chunk_images: list[np.ndarray | None],
    ) -> None:
        if not chunk:
            return
        _emit(
            self.progress_cb,
            self.scan.name,
            "chunk",
            chunk[0].index,
            self._completed,
            len(self.scan),
        )
        pending: list[tuple[Frame, Any]] = []
        for frame, raw_image in zip(chunk, chunk_images):
            if _cancel_requested(self.cancel_token):
                self._mark_cancelled()
                break
            _emit(self.progress_cb, self.scan.name, "load", frame.index, self._completed, len(self.scan))
            _emit(self.progress_cb, self.scan.name, "integrate", frame.index, self._completed, len(self.scan))
            if self._worker is None:
                try:
                    reduction = _reduce_frame(
                        frame,
                        raw_image,
                        self.plan,
                        self._integrators,
                        self._plan_masks,
                        self._frame_masks,
                        cancel_token=self.cancel_token,
                        warned_monitor_keys=self._warned_monitor_keys,
                        plan_derived=self._plan_derived,
                        strict=self.strict,
                    )
                except _ReductionCancelled:
                    self._mark_cancelled()
                    break
                except BaseException as exc:
                    # Per-frame integration failure (incl. a loud StrictnessError):
                    # record + SKIP this frame, never abort the whole chunk — mirror
                    # the streaming submit path so chunked is symmetric and honours
                    # "reject per frame, never abort a whole-scan save".  The other
                    # frames still process; finish() re-raises once (fail-loud).
                    self._record_failure(exc)
                    continue
                pending.append((frame, reduction))
            else:
                pending.append((
                    frame,
                    self._worker.submit(
                        _reduce_frame,
                        frame,
                        raw_image,
                        self.plan,
                        self._integrators,
                        # PERF: share the session's persistent mask cache with
                        # the worker (ThreadPoolExecutor => shared memory) so the
                        # bool mask is expanded once per detector shape, not once
                        # per frame per worker.  Keyed by image shape; a dict set
                        # is atomic under the GIL and a concurrent first-write
                        # recomputes the identical array, so sharing is safe.
                        self._plan_masks,
                        self._frame_masks,
                        self.cancel_token,
                        self._warned_monitor_keys,
                        plan_derived=self._plan_derived,
                        strict=self.strict,
                    ),
                ))

        pos = -1
        try:
            for pos, (frame, reduction_or_future) in enumerate(pending):
                try:
                    reduction = (
                        reduction_or_future
                        if self._worker is None
                        else reduction_or_future.result()
                    )
                except _ReductionCancelled:
                    self._mark_cancelled()
                    _cancel_pending_futures(pending[pos + 1:], worker=self._worker)
                    break
                except BaseException as exc:
                    # Per-frame integration failure (incl. a loud StrictnessError)
                    # surfacing from the worker future: record + SKIP, never abort
                    # the chunk — symmetric with the streaming submit path.  The
                    # outer BaseException handler still covers sink/IO failures.
                    self._record_failure(exc)
                    continue
                idx = int(frame.index)
                # Re-feeding an already-processed index (reintegrate / replace
                # re-feed) is a *replace*, not a new completion: overwrite the
                # product, re-emit to the sink as a replace where supported, and do
                # not double-count progress -- ``n_processed`` must never exceed the
                # number of distinct frames in the scan.
                replacing = idx in self._seen_idxs
                self._seen_idxs.add(idx)
                if self.retain_products:
                    self._products[idx] = reduction
                if replacing:
                    _emit_sink_replace(self._sink, frame, reduction)
                else:
                    self._sink.write(frame, reduction)
                # The top-level sink hook returned: record the DISTINCT label
                # identity (§4.1) — a re-fed index never double-counts — plus
                # the attempt-axis write fact (kept exact in both modes).
                self._written_labels.add(idx)
                self._written_attempts += 1
                _emit(self.progress_cb, self.scan.name, "write", frame.index, self._completed, len(self.scan))
                if self.clear_frame_images:
                    frame.image = None; frame.point_variance = None
                    frame.background = None
                    _clear_source_frame_image(self.source, frame.index)
                if _cancel_requested(self.cancel_token):
                    self._mark_cancelled()
                    _cancel_pending_futures(pending[pos + 1:], worker=self._worker)
                    break
        except BaseException:
            # An arbitrary error (a worker raise out of future.result(), or a
            # sink.write failure) previously exited the loop WITHOUT cancelling
            # the tail futures or releasing the chunk's image refs -- a
            # persistent GUI session then held them until close.  Cancel and
            # release, then re-raise the original error.
            _cancel_pending_futures(pending[pos + 1:], worker=self._worker)
            if self.clear_frame_images:
                # D6: cancel() cannot stop a future that is already RUNNING;
                # that worker re-pins frame.image (top of _reduce_frame)
                # AFTER an immediate clear, leaving the raw held until
                # session close.  Order the clear AFTER the running tail has
                # finished -- pyFAI integrations terminate, and the
                # cancelled-before-start futures resolve instantly, so this
                # wait is bounded by the in-flight tail of one chunk.
                _wait_pending_futures(pending[pos + 1:], worker=self._worker)
                for _frame, _ in pending:
                    try:
                        _frame.image = None; _frame.point_variance = None
                        _frame.background = None
                    except Exception:
                        pass
            raise


def run_reduction(
    plan: ReductionPlan,
    scan: Scan | FrameSource,
    sink: ReductionSink | Iterable[ReductionSink] | None = None,
    *,
    chunk_size: int = 1,
    clear_frame_images: bool | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    executor: Any | None = None,
    gi_freeze_mode: str | None = None,
    execution: str | None = None,
    inflight_max: int | None = None,
    retain_products: bool | None = None,
    strict: StrictPolicy | None = None,
    angular_support: Any = None,
) -> ReductionResult:
    """Run a headless reduction job over all frames in ``scan`` or a source.

    This one-orchestrating-thread owner uses raw ``ACCEPTED(None)``; direct
    sessions may supply ``accept_cb(frame, publish_acceptance)``.

    Parameters
    ----------
    plan
        Content of the reduction (what to integrate, mask, thresholds,
        optional :class:`GIMode`).
    scan
        Frames + scan-level context (PONI / integrator / motors), or any
        :class:`FrameSource` that can be materialized into one.
    sink
        Where to send per-frame :class:`FrameReduction`.  Defaults to
        an in-memory :class:`MemorySink`.
    chunk_size
        Frames per progress chunk.  Larger values amortise the
        ``"chunk"`` progress event over more frames but don't change
        the per-frame compute path.  Default 1.
    clear_frame_images
        Set each frame's cached image/background to ``None`` after writing to
        the sink.  ``None`` (default) auto-selects ``True`` for streaming
        durable-sink runs and ``False`` otherwise.  Cheap memory bound for
        long lazy-loaded scans.
    progress_cb
        Called as ``cb(ReductionProgress)`` after every stage.
    cancel_token
        Polled per frame; cancellation stops at the next frame
        boundary (pyFAI doesn't yield mid-integration).
    executor
        Optional execution policy for per-frame work inside each chunk.  Pass
        an executor with ``submit()``, ``True`` for a default
        :class:`ThreadPoolExecutor`, or an integer worker count.  Sink writes
        remain ordered on the caller thread.  A returned Future need expose
        only a blocking, no-argument ``result()``; a ``"streaming"`` executor
        must also be asynchronous (``submit()`` returns before the submitted
        callable needs its decision), driven from one orchestrating thread.
    gi_freeze_mode
        Optional grazing-incidence common-grid freeze policy.  ``"first_frame"``
        scouts the first frame; ``"scout_union"`` scouts first+last (or
        ``plan.extra["gi_freeze_scout_indices"]``) and freezes the missing
        output-axis ranges before the main reduction.  Explicit caller ranges
        are preserved.
    execution
        ``None`` (default) auto-selects ``"streaming"`` for durable sinks such
        as :class:`NexusSink` / :class:`XYESink`, and ``"chunked"`` for
        in-memory/no-sink calls.  Pass ``"chunked"`` or ``"streaming"``
        explicitly to override.  Streaming submits each frame to a bounded
        in-flight window drained by one writer thread (out-of-order completion,
        single-writer sink) — the same engine xdart's GUI uses by default,
        exposed here so notebook/headless callers get it without hand-driving
        :class:`ReductionSession`.
    inflight_max
        Streaming only: max frames in flight (defaults to ``2 × workers``).
        Bounds peak memory for a fast source feeding a slower reduce.
    retain_products
        Whether ``result.frames`` accumulates every :class:`FrameReduction`
        (full 2D arrays — ~14 GB on a 10k-frame 2D scan).  ``None`` (default)
        auto-selects: ``False`` for STREAMING runs into a durable sink (the
        data lands on disk per frame; read it back from the file), ``True``
        otherwise (MemorySink / no sink / chunked — ``result.frames`` is the
        only way to get results back).  Pass an explicit bool to override.
    strict
        :class:`~xrd_tools.core.strictness.StrictPolicy` — whether per-frame
        degradations (missing normalization, an all-dummy 2D integration) RAISE
        or degrade.  ``None`` (default) = :meth:`StrictPolicy.loud`: a headless
        run fails loudly instead of persisting bad data.  Pass
        ``StrictPolicy.graceful()`` for the GUI's never-abort behavior.
    """
    sink_obj = _coerce_sink(sink)
    durable_sink = not _sink_is_memory_only(sink_obj)
    if execution is None:
        execution = "streaming" if durable_sink else "chunked"
    if clear_frame_images is None:
        clear_frame_images = execution == "streaming" and durable_sink
    if retain_products is None:
        retain_products = not (execution == "streaming" and durable_sink)
    with ReductionSession(
        plan,
        scan,
        sink_obj,
        chunk_size=chunk_size,
        clear_frame_images=clear_frame_images,
        progress_cb=progress_cb,
        cancel_token=cancel_token,
        executor=executor,
        gi_freeze_mode=gi_freeze_mode,
        execution=execution,
        inflight_max=inflight_max,
        retain_products=retain_products,
        strict=strict if strict is not None else StrictPolicy.loud(),
        angular_support=angular_support,
    ) as session:
        if execution == "streaming":
            # Streaming drains via submit() (process() is rejected); feed every
            # frame, then finish() joins the writer and flushes.  submit()
            # returns False when it drops a frame (cancel / writer-death mid-
            # wait) — stop feeding promptly rather than spin the remaining frames
            # against a cancelled session.
            #
            # SOURCE-FED input seam (R2-R1): the pixels come from the ORIGINAL
            # FrameSource's sustained cursor via ``iter_chunks`` (ONE open handle,
            # native-dtype reads) on THIS producer thread, and are handed to
            # ``submit(frame, image)`` as decoded numpy arrays — so no live h5py/
            # fabio handle ever crosses into a reduction worker and the public
            # ``open_source(...) -> run_reduction(...)`` path never reopens the
            # file per frame.  The in-flight window bounds memory, so
            # the cursor cannot outrun the workers.  A plain ``Scan`` source
            # yields ``None`` images here and keeps its existing per-frame
            # (in-memory / lazy) load behavior unchanged.
            stop = False
            for chunk_frames, chunk_images in _iter_reduction_chunks(
                    session.source, session.scan, chunk_size, plan):
                for frame, image in zip(chunk_frames, chunk_images):
                    if _cancel_requested(session.cancel_token):
                        stop = True
                        break
                    if not session.submit(frame, image):
                        stop = True
                        break
                if stop:
                    break
        else:
            session.process()
        return session.finish()


def _normalize_gi_freeze_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    value = str(mode).strip().lower()
    if value in {"", "none", "pre_frozen", "pre-frozen"}:
        return None
    if value not in {"first_frame", "first-frame", "scout_union", "scout-union"}:
        raise ValueError(
            "gi_freeze_mode must be None, 'first_frame', or 'scout_union'; "
            f"got {mode!r}"
        )
    return value.replace("-", "_")


@dataclass(frozen=True, slots=True)
class PrepareDiagnostics:
    """Outcome of the whole-scan GI prepare pass (ADR-0006).

    ``status``:
      - ``"frozen"`` — scout indices pinned into ``plan.extra``; the downstream
        freeze (``ReductionSession(..., gi_freeze_mode="scout_union")`` or
        xdart's adapter) unions over them.
      - ``"skip"`` — nothing to do: non-GI plan, GI ranges already pinned, fixed/
        manual incidence, ``<2`` frames, or a single distinct incidence.
      - ``"unverifiable"`` — the whole-scan extent could NOT be established (the
        source can't be cheaply swept, or ``<2`` readable incidences): the caller
        WARNS and proceeds on the chunk/first-frame freeze (T0-4 policy).

    ``scout_metadata`` carries the resolved (read-only) metadata of the extreme
    frames as provenance — it is NOT a loadable source ref.  To LOAD a scout
    image, use ``scout_indices`` against the same source:
    ``source.frame_for(idx)`` (a lazy ``ScanFrame`` with ``source_path`` /
    ``source_frame_index`` / loader) or ``source.load_frame(idx)`` — no
    re-enumeration needed (the source you passed to ``prepare_gi_freeze`` is the
    loader).  Deeply immutable so a consumer can't mutate the provenance.
    """

    status: str
    reason: str = ""
    scout_indices: tuple[int, ...] = ()
    scout_metadata: tuple[MappingProxyType, ...] = ()


def _resolve_incidence(meta: Any, motor: Any) -> float | None:
    """Case-insensitive lookup of the incidence motor in a frame's metadata →
    float, or None if absent/non-numeric.  Verbatim port of xdart's
    ``_resolve_incidence_from_meta`` so the headless extremes match the GUI's."""
    if not isinstance(meta, dict):
        return None
    ml = str(motor).lower()
    for key, val in meta.items():
        if str(key).lower() == ml:
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
    return None


def _scan_manifest(source: Any):
    """Probe the optional ``FrameSource.scan_manifest()`` capability (the
    Protocol is name-only ``runtime_checkable``, so a ``getattr`` probe lets a
    ``Scan`` / duck source without the method work).  Returns ``None`` on any
    failure — the caller treats that as 'unverifiable'."""
    fn = getattr(source, "scan_manifest", None)
    if not callable(fn):
        return None
    try:
        return fn()
    except Exception:
        return None


def _incidence_extremes(manifest: Any, motor: Any):
    """The image-free half of xdart's ``_gi_whole_scan_scout_entries``: from a
    ``[(frame_index, metadata), ...]`` manifest, decide the global GI scout.

    Returns ``(status, extremes)``:
      - ``("skip", [])`` — fixed/manual angle, ``<2`` frames, or one distinct
        incidence (the chunk/session freeze was never clipped);
      - ``("unverifiable", [])`` — no manifest, or ``<2`` readable incidences
        (cannot establish a global range → warn-and-proceed);
      - ``("found", [(lo_idx, lo_meta), (hi_idx, hi_meta)])`` — a real sweep; the
        extremes are chosen BY RESOLVED INCIDENCE VALUE, never positionally.
    """
    try:
        float(motor)            # fixed/manual: one angle for the whole scan
        return "skip", []
    except (TypeError, ValueError):
        pass
    if manifest is None:
        return "unverifiable", []
    if len(manifest) < 2:
        return "skip", []       # single-frame scan: no incidence range
    resolved = []
    for idx, meta in manifest:
        ang = _resolve_incidence(meta, motor)
        if ang is not None:
            resolved.append((ang, int(idx), meta))
    if len(resolved) < 2:
        # ≥2 frames but we can't read incidence for two of them: cannot
        # establish the global range → fail to 'unverifiable' (warn-and-proceed).
        return "unverifiable", []
    lo = min(resolved, key=lambda r: r[0])
    hi = max(resolved, key=lambda r: r[0])
    if lo[0] == hi[0]:          # no incidence sweep → chunk grid is fine
        return "skip", []
    return "found", [(lo[1], lo[2]), (hi[1], hi[2])]


def prepare_gi_freeze(
    source: Any,
    plan: ReductionPlan,
    *,
    incidence_motor: Any = None,
) -> tuple[ReductionPlan, PrepareDiagnostics]:
    """Whole-scan GI prepass (ADR-0006): scout *source*'s full metadata extent
    and return a COPY of *plan* with ``extra["gi_freeze_scout_indices"]`` pinned
    to the GLOBAL incidence extremes, plus a :class:`PrepareDiagnostics`.

    Computes WHICH FRAMES only — it never loads detector images and never
    integrates.  Hand the returned plan to the freeze step
    (``ReductionSession(plan2, source, gi_freeze_mode="scout_union")``, or xdart's
    ``freeze_live_scan_gi_ranges``) and the existing ``_apply_gi_freeze_policy``
    unions those pinned frames instead of chunk-1's first/last — the fix for the
    codex-P1 chunk-clip.  GI-only; non-GI plans pass through with ``"skip"``.
    Never raises for an unenumerable source.

    ``incidence_motor`` defaults to ``plan.gi.incidence_motor``.
    """
    if plan.gi is None:
        return plan, PrepareDiagnostics("skip", reason="non-GI plan")
    # Already-pinned ranges: the freeze is a no-op, so don't even enumerate
    # (preserves the T0-3 silent skip).
    if (_gi_1d_freeze_key(plan) is None and not _gi_2d_freeze_keys(plan)
            and not any(_gi_2d_freeze_keys(_companion_plan(plan, mode))
                        for mode in companion_modes_2d(plan))):
        return plan, PrepareDiagnostics(
            "skip", reason="GI output ranges already pinned")
    motor = incidence_motor
    if motor is None:
        motor = getattr(plan.gi, "incidence_motor", None)
    manifest = _scan_manifest(source)
    status, extremes = _incidence_extremes(manifest, motor)
    if status != "found":
        reason = {
            "skip": "fixed/single incidence or <2 frames",
            "unverifiable": "whole-scan incidence extent could not be "
                            "established — warn and proceed on the chunk freeze",
        }.get(status, "")
        return plan, PrepareDiagnostics(status, reason=reason)
    indices = tuple(int(idx) for idx, _meta in extremes)
    meta = tuple(MappingProxyType(dict(m)) for _idx, m in extremes)
    new_extra = {**plan.extra, "gi_freeze_scout_indices": list(indices)}
    return replace(plan, extra=new_extra), PrepareDiagnostics(
        "frozen",
        reason=f"scout extremes pinned to frames {indices}",
        scout_indices=indices,
        scout_metadata=meta,
    )


def _apply_gi_freeze_policy(
    plan: ReductionPlan,
    scan: Scan,
    *,
    freeze_policy: str | None,
    fi: Any,
    initial_incident_angle: float | None,
    warned_monitor_keys: set[str] | None = None,
    reuse: WarmIntegrators | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> ReductionPlan:
    """Return a copy of *plan* with missing GI output ranges frozen.

    The pre-pass is intentionally bounded: live mode can use ``first_frame``,
    while batch mode can use ``scout_union`` over first+last or an explicit
    ``plan.extra["gi_freeze_scout_indices"]`` iterable.  Existing explicit
    ranges win; the freeze only fills missing output-axis ranges so notebook
    callers can still choose their own grids exactly.
    """

    if freeze_policy is None or plan.gi is None or not scan.frames:
        return plan

    companions = companion_modes_2d(plan)
    if companions:
        # Freeze the primary with the companions set aside (a scout must not
        # integrate them on an unfrozen grid), then each companion as its own
        # single-mode plan, so every map gets its own correctly interpreted
        # ranges from the same scout frames.
        primary = _apply_gi_freeze_policy(
            replace(plan, extra={k: v for k, v in plan.extra.items()
                                 if k != "enabled_modes_2d"}),
            scan, freeze_policy=freeze_policy, fi=fi,
            initial_incident_angle=initial_incident_angle,
            warned_monitor_keys=warned_monitor_keys, reuse=reuse, cancelled=cancelled,
        )
        frozen = dict(plan.extra.get(COMPANION_RANGES_2D) or {})
        origins = {key: dict(value) for key, value in (primary.extra.get(GI_RANGE_ORIGINS) or {}).items()}
        for mode in companions:
            _gi_freeze_check(cancelled)  # between output projections
            single_plan = _apply_gi_freeze_policy(
                _companion_plan(plan, mode), scan, freeze_policy=freeze_policy,
                fi=fi, initial_incident_angle=initial_incident_angle,
                warned_monitor_keys=warned_monitor_keys, reuse=reuse, cancelled=cancelled,
            )
            single = single_plan.integration_2d
            if (single_plan.extra.get(GI_RANGE_ORIGINS) or {}).get("2d"):
                origins[f"2d:{mode}"] = dict(single_plan.extra[GI_RANGE_ORIGINS]["2d"])
            frozen[mode] = {
                key: value for key, value in _gi_ranges_2d(single, mode).items() if value is not None
            }
        return replace(primary, extra={
            **primary.extra,
            "enabled_modes_2d": plan.extra["enabled_modes_2d"],
            COMPANION_RANGES_2D: frozen,
            **({GI_RANGE_ORIGINS: origins} if origins else {}),
        })

    needs_1d = _gi_1d_freeze_key(plan)
    needs_2d = _gi_2d_freeze_keys(plan)
    if needs_1d is None and not needs_2d:
        return plan

    # GI-CORRECTIONS-1222 L4: a corrected output's Auto grid spans its admitted pixels at every pose (geometry only);
    # the uncorrected outputs keep their scouts
    spec = plan.gi_corrections
    extent_1d = (needs_1d if needs_1d is not None and plan.gi.mode_1d is not GI1DMode.CHI_GI
                 and _gi_output_corrected(spec, plan.gi.mode_1d) else None)
    extent_2d = set(needs_2d) if needs_2d and _gi_output_corrected(spec, plan.gi.mode_2d) else set()
    if extent_1d is not None or extent_2d:
        poses = _gi_extent_poses(plan, scan, freeze_policy)
        if not poses:
            raise GIFreezeError("no frame of this scan has a grazing-incidence angle (check the incidence motor "
                                f"{plan.gi.incidence_motor!r}): the corrected output's grid cannot be computed")
        origins = {key: dict(value) for key, value in (plan.extra.get(GI_RANGE_ORIGINS) or {}).items()}
        if extent_1d is not None:
            p1d = plan.integration_1d
            other = "radial_range" if extent_1d == "azimuth_range" else "azimuth_range"
            authored = {other: getattr(p1d, other)} if getattr(p1d, other) is not None else {}
            mode = plan.gi.mode_1d.value
            bounds = _gi_clamped(mode, gi_admitted_extents(plan, scan.integrator, mode=mode, keys=(extent_1d,),
                                                           poses=poses, authored=authored, cancelled=cancelled))
            plan = _replace_integration_1d_range(plan, extent_1d, bounds[extent_1d])
            origins.setdefault("1d", {})[extent_1d] = "admitted_support"
            needs_1d = None
        if extent_2d:
            p2d = plan.integration_2d
            mode = plan.gi.mode_2d.value
            authored = {key: value for key, value in _gi_ranges_2d(p2d, mode).items()
                        if key not in extent_2d and value is not None}
            _gi_freeze_check(cancelled)  # between output projections
            bounds = _gi_clamped(mode, gi_admitted_extents(plan, scan.integrator, mode=mode, keys=sorted(extent_2d),
                                                           poses=poses, authored=authored, cancelled=cancelled))
            plan = _replace_integration_2d_ranges(plan, bounds)
            origins.setdefault("2d", {}).update({key: "admitted_support" for key in bounds})
            needs_2d = set(needs_2d) - extent_2d
        plan = replace(plan, extra={**plan.extra, GI_RANGE_ORIGINS: origins})
        if needs_1d is None and not needs_2d:
            return plan

    scout_indices = _gi_freeze_scout_indices(plan, scan, freeze_policy)
    if not scout_indices:
        return plan

    scout_integrators = _ReductionIntegratorProvider(
        scan=scan,
        plan=plan,
        ai=scan.integrator,
        fi=fi,
        initial_incident_angle=initial_incident_angle,
        reuse=reuse,
        role="scout",
    )
    try:
        scout_results_1d: list[IntegrationResult1D] = []
        scout_results_2d: list[IntegrationResult2D] = []
        masks: dict[tuple[int, int], np.ndarray | None] = {}
        for idx in scout_indices:
            _gi_freeze_check(cancelled)  # one scout frame at a time
            frame = scan._frame_by_index[int(idx)]
            was_empty = frame.image is None
            reduction = _reduce_frame(frame, None, plan, scout_integrators, masks,
                                      warned_monitor_keys=warned_monitor_keys)
            if reduction.result_1d is not None:
                scout_results_1d.append(reduction.result_1d)
            if reduction.result_2d is not None:
                if _is_all_dummy_2d(reduction.result_2d, signed=_signed_point_difference(reduction.metadata)):
                    continue
                scout_results_2d.append(reduction.result_2d)
            if was_empty:
                frame.image = None; frame.point_variance = None

        out = plan
        if needs_1d is not None and scout_results_1d:
            from xrd_tools.integrate.gid import freeze_common_axis

            key, rng = freeze_common_axis(
                scout_results_1d,
                gi_mode_1d=out.gi.mode_1d.value,
            )
            if rng is not None and key == needs_1d:
                out = _replace_integration_1d_range(out, key, rng)
            elif key == needs_1d:
                # Mirror the 2D branch's fail-loud: a degenerate scout (blank /
                # all-masked / collapsed span -> rng None) silently skipped the
                # 1D freeze, leaving per-frame auto axes that the writer's
                # uniform-axes validator rejects MID-RUN, frames already on disk
                # and far from the root cause.
                raise GIFreezeError(
                    "GI 1D freeze scout produced a degenerate axis range; "
                    "check the incident angle / mask / threshold."
                )
        elif needs_1d is not None:
            raise GIFreezeError(
                "GI 1D freeze scout produced no usable 1D results; "
                "check the incident angle / incidence motor."
            )
        if needs_2d and scout_results_2d:
            from xrd_tools.integrate.gid import freeze_common_axes_2d

            ranges = freeze_common_axes_2d(
                scout_results_2d,
                gi_mode_2d=out.gi.mode_2d.value,
            )
            out = _replace_integration_2d_ranges(
                out,
                {
                    key: value
                    for key, value in ranges.items()
                    if key in needs_2d
                },
            )
        elif needs_2d:
            raise GIFreezeError(
                "GI 2D freeze scout produced no non-dummy 2D results; "
                "check the incident angle / incidence motor."
            )
    except BaseException:
        scout_integrators.discard()  # a failed scout or freeze: nothing it built goes back
        if reuse is not None:
            # Angle handbacks were provisional within this sequential scout phase.
            # No worker starts before the entire freeze succeeds.
            reuse.clear()
        raise
    scout_integrators.give_back()  # reduction and freeze both succeeded
    return out
def _signed_point_difference(metadata: Mapping[str, Any]) -> bool:
    point = metadata.get("point_images", metadata.get("average_point_images"))
    return isinstance(point, Mapping) and point.get("operation") == "difference"


def _is_all_dummy_2d(result: IntegrationResult2D, *, dummy: float = -1.0, signed: bool = False) -> bool:
    intensity = getattr(result, "intensity", None)
    if intensity is None:
        return False
    arr = np.asarray(intensity, dtype=float)
    if arr.size == 0:
        return True
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return True
    return not signed and bool(np.all(finite <= dummy))


def _gi_freeze_scout_indices(
    plan: ReductionPlan,
    scan: Scan,
    freeze_policy: str,
) -> list[int]:
    extra = getattr(plan, "extra", None) or {}
    explicit = extra.get("gi_freeze_scout_indices") if isinstance(extra, dict) else None
    if explicit is not None:
        allowed = set(scan.frame_indices)
        out = []
        for value in explicit:
            idx = int(value)
            if idx not in allowed:
                raise ValueError(f"GI freeze scout frame {idx} is not in scan {scan.name!r}")
            if idx not in out:
                out.append(idx)
    elif freeze_policy == "first_frame" or len(scan.frames) == 1:
        out = [int(scan.frames[0].index)]
    else:
        out = [int(scan.frames[0].index), int(scan.frames[-1].index)]
    # An energy scan's lowest- and highest-energy frames bound its q extents too.
    wavelengths = _energy_scan_wavelengths(plan)
    listed = [int(label) for label in scan.frame_indices if int(label) in (wavelengths or {})]
    for idx in ((min(listed, key=wavelengths.get), max(listed, key=wavelengths.get)) if listed else ()):
        if idx not in out:
            out.append(idx)
    return out


def _gi_1d_freeze_key(plan: ReductionPlan) -> str | None:
    if plan.gi is None or plan.integration_1d is None:
        return None
    from xrd_tools.integrate.gid import gi_1d_output_axis_key

    key = gi_1d_output_axis_key(plan.gi.mode_1d.value)
    return key if getattr(plan.integration_1d, key) is None else None


def _gi_2d_freeze_keys(plan: ReductionPlan) -> set[str]:
    if plan.gi is None or plan.integration_2d is None:
        return set()
    ranges = _gi_ranges_2d(plan.integration_2d, plan.gi.mode_2d.value)
    return {key for key, value in ranges.items() if value is None}


class SavedGIGridRefused(ValueError):
    """An Append cannot verify the saved GI grid it must reuse (GI-APPEND-AXIS); Overwrite rebuilds the output."""


def _grid_refusal(mode: str) -> SavedGIGridRefused:
    return SavedGIGridRefused(f"Append could not verify the saved grazing-incidence grid for {mode}. Choose "
                              "Overwrite to rebuild this output.")


def _bin_centers(bounds: tuple[float, float], count: int) -> np.ndarray:
    """The output centers a histogram over ``bounds`` with ``count`` bins gives (each bin's midpoint)."""
    low, high = float(bounds[0]), float(bounds[1])
    return low + (high - low) * (np.arange(count, dtype=np.float64) + 0.5) / count


#: How far, in float32 steps of the range's magnitude, the centers a recorded range gives may sit from the saved float32
#: centers and still be that grid. Independent of the bin count: pyFAI's engines widen the upper bound by float32
#: epsilon and store centers in float32, each a few such steps; a refrozen grid moves an end by thousands of them. The
#: stack writer's own bit-exact check of the produced axis stays the final word.
_GRID_TOLERANCE_ULPS = 10.0


def _grid_reproduces(bounds: Any, centers: np.ndarray) -> bool:
    """Whether ``bounds`` gives the saved (float32) centers, within ``_GRID_TOLERANCE_ULPS`` float32 steps."""
    try:
        low, high = (float(value) for value in bounds)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(low) and np.isfinite(high) and high > low) or centers.size < 1:
        return False
    tolerance = _GRID_TOLERANCE_ULPS * float(np.finfo(np.float32).eps) * max(abs(low), abs(high))
    return bool(np.all(np.abs(_bin_centers((low, high), centers.size) - centers) <= tolerance))


#: pyFAI's histogram engines widen an upper bound by float32 epsilon so its last edge is included.
_EPS32 = 1.0 + float(np.finfo(np.float32).eps)


def _cython_histogram_centers(bounds: tuple[float, float], count: int) -> np.ndarray:
    """The float32 output centers pyFAI's Cython histogram engine gives for ``bounds`` (its default GI method):
    ``low + (i + 1/2) (upper(high) - low) / n``, ``upper`` widening by float32 epsilon. Reproduces saved q_oop, qip and
    qoop axes bit for bit from their recorded ranges."""
    low, high = float(bounds[0]), float(bounds[1])
    upper = high * _EPS32 if high > 0.0 else high / _EPS32
    return np.asarray(low + (np.arange(count, dtype=np.float64) + 0.5) * ((upper - low) / count), np.float32)


def _bounds_from_centers(centers: np.ndarray, method: Any) -> tuple[float, float] | None:
    """The histogram bounds that give exactly the saved float32 centers on pyFAI's Cython engine, or None when they
    cannot be fixed with certainty (another engine, a single bin, or no bounds inside every center's rounding).

    Each stored center confines its exact value to its float32 rounding interval; a small linear program finds the
    offset and bin width strictly inside all of them, and the result is kept only if it reproduces every saved center
    bit for bit (the stack writer's durability readback compares axes exactly)."""
    if str(method or "cython").lower() != "cython":
        return None
    saved = np.asarray(centers, dtype=np.float32)
    count = int(saved.size)
    if count < 2 or not np.all(np.isfinite(saved)):
        return None
    from scipy.optimize import linprog  # noqa: PLC0415
    value = saved.astype(np.float64)
    below = (np.nextafter(saved, np.float32(-np.inf)).astype(np.float64) + value) / 2.0
    above = (value + np.nextafter(saved, np.float32(np.inf)).astype(np.float64)) / 2.0
    index = np.arange(count, dtype=np.float64) + 0.5
    # a least-squares line first, then small corrections in units far below a float32 step, so the solver's own
    # feasibility tolerance (about 1e-7) sits far inside every rounding interval
    width0, low0 = np.polyfit(index, value, 1)
    fitted = low0 + width0 * index
    scale = 1e-10 * max(1.0, float(np.max(np.abs(value))))
    rows = np.concatenate([np.column_stack([-np.ones(count), -index, np.ones(count)]),
                           np.column_stack([np.ones(count), index, np.ones(count)])])
    limits = np.concatenate([(fitted - below) / scale, (above - fitted) / scale])
    try:
        found = linprog([0.0, 0.0, -1.0], A_ub=rows, b_ub=limits,
                        bounds=[(None, None), (None, None), (0.0, None)], method="highs")
    except ValueError:
        return None
    if not found.success or not found.x[2] > 0.0:
        return None
    low, width = float(low0 + scale * found.x[0]), float(width0 + scale * found.x[1])
    if not width > 0.0:
        return None
    upper = low + count * width
    bounds = (low, upper / _EPS32 if upper > 0.0 else upper * _EPS32)
    return bounds if np.array_equal(_cython_histogram_centers(bounds, count), saved) else None


def bind_saved_gi_grid(plan: ReductionPlan, saved: Any) -> ReductionPlan:
    """The plan with every automatic GI output range an Append would freeze taken from the output's saved grid
    (GI-APPEND-AXIS; codex/DESIGN-GI-APPEND-AXES.md, signed off 2026-11-28).

    The primary's ranges are the effective ones its Run recorded (``bai_1d_args`` / ``bai_2d_args``) and must reproduce
    the saved axis centers; a companion's are rebuilt from its own saved axes and verified the same way. Ranges the
    plan already sets (an authored window) are kept. Anything that cannot be verified refuses before any writer opens.
    The returned plan has nothing left to freeze, so the Append reads no scout frame.
    """
    if plan.gi is None:
        return plan
    groups = saved.groups
    one_key = _gi_1d_freeze_key(plan)
    if one_key is not None:
        group = groups.get("integrated_1d")
        bounds = saved.bai_1d_args.get(one_key)
        if group is None or not _grid_reproduces(bounds, group.axes[0]):
            raise _grid_refusal(str(plan.gi.mode_1d.value))
        plan = _replace_integration_1d_range(plan, one_key, tuple(map(float, bounds)))
    two_keys = _gi_2d_freeze_keys(plan)
    if two_keys:
        group = groups.get("integrated_2d")
        if group is None:
            raise _grid_refusal(str(plan.gi.mode_2d.value))
        axis_of = {"x_range": 0, "radial_range": 0, "y_range": 1, "azimuth_range": 1}
        ranges = {}
        for key in sorted(two_keys):
            bounds = saved.bai_2d_args.get(key)
            if not _grid_reproduces(bounds, group.axes[axis_of[key]]):
                raise _grid_refusal(str(plan.gi.mode_2d.value))
            ranges[key] = tuple(map(float, bounds))
        plan = _replace_integration_2d_ranges(plan, ranges)
    companions = companion_modes_2d(plan)
    if companions:
        from xrd_tools.io.schema import mode_subgroup_name  # noqa: PLC0415
        frozen = {mode: dict(values) for mode, values in (plan.extra.get(COMPANION_RANGES_2D) or {}).items()}
        for mode in companions:
            keys = ("x_range", "y_range") if mode == GI2DMode.QIP_QOOP.value else ("radial_range", "azimuth_range")
            own = frozen.setdefault(mode, {})
            missing = [key for key in keys if own.get(key) is None]
            if not missing:
                continue
            group = groups.get(f"integrated_2d/{mode_subgroup_name(mode)}")
            if group is None:
                raise _grid_refusal(mode)
            for key in missing:
                # GIMode.method is the GI integrations' own engine (default "cython"), as each companion uses
                bounds = _bounds_from_centers(group.axes[0 if key in ("x_range", "radial_range") else 1],
                                              plan.gi.method)
                if bounds is None:
                    raise _grid_refusal(mode)
                own[key] = bounds
        plan = replace(plan, extra={**plan.extra, COMPANION_RANGES_2D: frozen})
    # each saved output's range origins (L4), so the appended rows' applied states equal the saved ones
    from xrd_tools.io.schema import mode_subgroup_name  # noqa: PLC0415
    origins = {}
    for key, name in (("1d", "integrated_1d"), ("2d", "integrated_2d"), *(
            (f"2d:{mode}", f"integrated_2d/{mode_subgroup_name(mode)}") for mode in companions)):
        group = groups.get(name)
        if group is not None and getattr(group, "origins", None):
            origins[key] = dict(group.origins)
    if origins:
        plan = replace(plan, extra={**plan.extra, GI_RANGE_ORIGINS: origins})
    return plan


class GIExtentRefused(SavedGIGridRefused):
    """A reopened Append's new frames admit pixels beyond a corrected output's saved extent (L4; A4's strict half)."""


_GIExtentPose = tuple[float, float, float | None]  # pitch, projection wavelength, admitted optical energy


def _gi_ranges_2d(p2d: Any, mode: str) -> dict[str, Any]:
    if mode == GI2DMode.QIP_QOOP.value:
        return {"x_range": p2d.extra.get("x_range", p2d.radial_range),
                "y_range": p2d.extra.get("y_range", p2d.azimuth_range)}
    return {"radial_range": p2d.radial_range, "azimuth_range": p2d.azimuth_range}


def _gi_extent_checks(plan: ReductionPlan) -> list[tuple[str, ReductionPlan, tuple[str, ...], dict, dict]]:
    """The outputs whose automatic ranges came from admitted support (``GI_RANGE_ORIGINS``: a corrected output's
    frozen or saved extent), each as (mode, plan of that mode, those keys, its authored windows, bounds)."""
    origins = (plan.extra or {}).get(GI_RANGE_ORIGINS) or {}
    checks: list[tuple[str, ReductionPlan, tuple[str, ...], dict, dict]] = []

    def strict(own):
        return tuple(sorted(key for key, origin in (own or {}).items() if origin == "admitted_support"))
    keys = strict(origins.get("1d"))
    if keys and plan.integration_1d is not None:
        p1d = plan.integration_1d
        authored = {key: getattr(p1d, key) for key in ("radial_range", "azimuth_range")
                    if key not in keys and getattr(p1d, key) is not None}
        checks.append((plan.gi.mode_1d.value, plan, keys, authored,
                       {key: getattr(p1d, key) for key in keys}))

    def two_d(mode, plan_of_mode, ranges, own):
        keys = strict(own)
        if not keys:
            return
        checks.append((mode, plan_of_mode, keys, {key: value for key, value in ranges.items()
                                                  if key not in keys and value is not None},
                       {key: ranges[key] for key in keys}))
    if plan.integration_2d is not None:
        mode = plan.gi.mode_2d.value
        two_d(mode, plan, _gi_ranges_2d(plan.integration_2d, mode), origins.get("2d"))
    for mode, ranges in (plan.extra.get(COMPANION_RANGES_2D) or {}).items():
        companion = _companion_plan(plan, mode)
        two_d(mode, companion, _gi_ranges_2d(companion.integration_2d, mode), origins.get(f"2d:{mode}"))
    return checks


def gi_extent_overreach(plan: ReductionPlan, scan: Any, *, labels: Iterable[int],
                        known: dict[_GIExtentPose, frozenset[str]] | None = None,
                        cancelled: Callable[[], bool] | None = None) -> dict[str, tuple[int, ...]]:
    """Which corrected outputs' automatic extents (origin: admitted support) the frames ``labels`` reach beyond, and at
    which of those labels: each distinct pose and energy is evaluated with the
    freeze's own extent owner; within ``_GRID_TOLERANCE_ULPS`` float32 steps of a bound is the same grid (a companion's
    saved bounds are rebuilt from its float32 centres). Outputs without a recorded origin are not checked. ``known``
    (the caller's, for one plan and integrator) memoizes each evaluated pose's outputs beyond, so a Live session at a
    repeated pose pays once (9.4 Mpixel, three corrected outputs: 1.6 s a pose). ``cancelled`` is asked before each
    pose (``GIFreezeCancelled``)."""
    checks = _gi_extent_checks(plan)
    if not checks or plan.gi is None or scan is None or getattr(scan, "integrator", None) is None:
        return {}
    frames = scan._frame_by_index
    by_pose: dict[_GIExtentPose, list[int]] = {}
    selected = (frames[int(label)] for label in labels if int(label) in frames)
    for label, pose in _gi_resolvable_poses(plan, scan.integrator, selected):
        by_pose.setdefault(pose, []).append(label)
    beyond: dict[str, set[int]] = {}
    for pose, pose_labels in by_pose.items():
        modes = None if known is None else known.get(pose)
        if modes is None:
            reached = set()
            for mode, plan_of_mode, keys, authored, bounds in checks:
                try:
                    extents = gi_admitted_extents(plan_of_mode, scan.integrator, mode=mode, keys=keys, poses=(pose,),
                                                  authored=authored, pixel_margin=False, cancelled=cancelled)
                except GIFreezeError:
                    continue  # nothing of this output is admitted at that pose: nothing reaches beyond it
                for key in keys:
                    low, high = (float(value) for value in bounds[key])
                    tolerance = _GRID_TOLERANCE_ULPS * float(np.finfo(np.float32).eps) * max(abs(low), abs(high))
                    if extents[key][0] < low - tolerance or extents[key][1] > high + tolerance:
                        reached.add(mode)
            modes = frozenset(reached)
            if known is not None:
                known[pose] = modes
        for mode in modes:
            beyond.setdefault(mode, set()).update(pose_labels)
    return {mode: tuple(sorted(found)) for mode, found in sorted(beyond.items())}


def gi_extent_refusal(bound_plan: ReductionPlan, scan: Any, *, write_labels: tuple[int, ...],
                      cancelled: Callable[[], bool] | None = None) -> GIExtentRefused | None:
    """A reopened Append's refusal when its new frames reach beyond a corrected output's saved automatic extent
    (codex/DESIGN-GI-APPEND-AXES.md §2; DESIGN §5's frozen grid), or None. The bound plan carries the saved outputs'
    range origins (``bind_saved_gi_grid``); a legacy grid keeps the clipping report."""
    beyond = gi_extent_overreach(bound_plan, scan, labels=write_labels, cancelled=cancelled)
    if not beyond:
        return None
    mode = next(iter(beyond))
    return GIExtentRefused(f"The projected detector coverage of the new grazing-incidence frames extends beyond the "
                           f"saved {mode} grid. Choose Overwrite to rebuild this output with all frames.")


#: How many distinct new poses the clipping report checks (more are sampled evenly, extremes included). One pose's
#: unit arrays cost about 0.075 s each on a 3072 x 3072 detector (four units: 0.3 s per pose).
_CLIPPING_POSES = 8


def gi_grid_clipping(auto_plan: ReductionPlan, bound_plan: ReductionPlan, scan: Any, saved: Any, *,
                     saved_labels: tuple[int, ...], write_labels: tuple[int, ...]) -> dict[str, tuple[int, ...]]:
    """Which adopted automatic outputs the new frames' poses reach beyond, and at which frames (GI-APPEND-AXIS; the
    maintainer's legacy coverage policy, 2026-11-28: "Append, report clipping (Rec.)").

    The saved grid came from its Run's scouts, the endpoints of its frames; the new frames' extreme poses are compared
    with those endpoints the same way: each bound axis's pixel coordinate extent at that pose, in the saved axis's own
    units, from geometry alone (no image is read). A pose reaching more than half a bin past the saved endpoints'
    extent is clipped there; each distinct new pose is checked (up to ``_CLIPPING_POSES``, spread evenly). Returns output
    label -> clipped frame labels (empty when nothing is clipped).
    """
    if bound_plan.gi is None or scan is None or getattr(scan, "integrator", None) is None or not write_labels:
        return {}
    frames = {int(frame.index): frame for frame in scan.frames}
    checks: list[tuple[str, str, int, tuple[float, float], int]] = []  # (output, unit, axis, bounds, bins)
    one_key = _gi_1d_freeze_key(auto_plan)
    group = saved.groups.get("integrated_1d")
    if one_key is not None and group is not None and group.origins.get(one_key) != "admitted_support":
        bounds = getattr(bound_plan.integration_1d, one_key)
        checks.append((str(bound_plan.gi.mode_1d.value), group.units[0], 0, bounds, group.axes[0].size))
    group = saved.groups.get("integrated_2d")
    if group is not None:
        p2d = bound_plan.integration_2d
        for key in sorted(_gi_2d_freeze_keys(auto_plan)):
            if group.origins.get(key) == "admitted_support":
                continue  # a corrected extent: gi_extent_refusal checks it strictly
            axis = 0 if key in ("x_range", "radial_range") else 1
            bounds = p2d.extra.get(key) if key in ("x_range", "y_range") else getattr(p2d, key)
            checks.append((str(bound_plan.gi.mode_2d.value), group.units[axis], axis, bounds, group.axes[axis].size))
    from xrd_tools.io.schema import mode_subgroup_name  # noqa: PLC0415
    auto_companions = (auto_plan.extra.get(COMPANION_RANGES_2D) or {})
    for mode, ranges in (bound_plan.extra.get(COMPANION_RANGES_2D) or {}).items():
        group = saved.groups.get(f"integrated_2d/{mode_subgroup_name(mode)}")
        if group is None:
            continue
        for key, bounds in ranges.items():
            if (auto_companions.get(mode) or {}).get(key) is not None:
                continue  # an authored companion range: clipped as requested
            if group.origins.get(key) == "admitted_support":
                continue  # a corrected extent: gi_extent_refusal checks it strictly
            axis = 0 if key in ("x_range", "radial_range") else 1
            checks.append((mode, group.units[axis], axis, bounds, group.axes[axis].size))
    if not checks:
        return {}

    def pose(label):
        return float(_resolve_gi_incident_angle(frames[int(label)], bound_plan.gi))
    old = sorted({pose(label) for label in (saved_labels[0], saved_labels[-1]) if int(label) in frames})
    new = {int(label): pose(label) for label in write_labels if int(label) in frames}
    if not old or not new:
        return {}
    # every distinct new pose up to _CLIPPING_POSES, else that many spread evenly from the smallest to the largest
    distinct = sorted(set(new.values()))
    if len(distinct) > _CLIPPING_POSES:
        picks = np.unique(np.linspace(0, len(distinct) - 1, _CLIPPING_POSES).round().astype(int))
        distinct = [distinct[int(index)] for index in picks]
    extremes = distinct
    import pyFAI.units as U  # noqa: PLC0415
    from xrd_tools.integrate.gid import _fiber_from_integrator  # noqa: PLC0415
    shape = tuple(int(n) for n in scan.integrator.detector.shape)
    gi = bound_plan.gi
    extent: dict[tuple[float, str], tuple[float, float]] = {}
    for angle in sorted(set(old) | set(extremes)):
        with _PYFAI_COLD_GEOMETRY_LOCK:  # per pose: pyFAI compiles unit formulas; other sessions wait one pose at most
            fi = _fiber_from_integrator(scan.integrator, incident_angle=angle, tilt_angle=float(gi.tilt_angle),
                                        sample_orientation=int(gi.sample_orientation))
            for unit_name in sorted({check[1] for check in checks}):
                unit = U.get_unit_fiber(unit_name, incident_angle=np.radians(angle),
                                        tilt_angle=np.radians(float(gi.tilt_angle)),
                                        sample_orientation=int(gi.sample_orientation))
                # the pose reset clears pyFAI's array cache, which would otherwise serve the first pose's values
                fi.reset_integrator(np.radians(angle), np.radians(float(gi.tilt_angle)), int(gi.sample_orientation))
                values = np.asarray(fi.array_from_unit(shape, "center", unit), dtype=np.float64)
                extent[(angle, unit_name)] = (float(np.nanmin(values)), float(np.nanmax(values)))
    clipped: dict[str, set[int]] = {}
    for output, unit_name, _axis, bounds, bins in checks:
        low = min(extent[(angle, unit_name)][0] for angle in old)
        high = max(extent[(angle, unit_name)][1] for angle in old)
        half = (float(bounds[1]) - float(bounds[0])) / max(1, int(bins)) / 2.0
        for angle in extremes:
            new_low, new_high = extent[(angle, unit_name)]
            if new_low < low - half or new_high > high + half:
                clipped.setdefault(output, set()).update(label for label, value in new.items() if value == angle)
    return {output: tuple(sorted(labels)) for output, labels in clipped.items()}


#: Where an automatic GI output range came from, by output and axis key, in ``plan.extra`` (GI-CORRECTIONS-1222 L4):
#: "admitted_support" for a corrected output frozen from its admitted pixels' extents.
GI_RANGE_ORIGINS = "gi_range_origins"


def _gi_output_corrected(spec: Any, mode: Any) -> bool:
    """Whether a GI output's admitted pixels or coordinates differ from the measured ones: the horizon is excluded
    (an optical factor) or refraction moves it (``_gi_dispatch``'s own rule)."""
    if spec is None:
        return False
    return bool(spec.optical or (spec.refraction and str(getattr(mode, "value", mode)) in _REFRACTED_MODES))


def _gi_extent_poses(plan: ReductionPlan, scan: Any, freeze_policy: str | None) -> tuple[_GIExtentPose, ...]:
    """The distinct pose and energy states for corrected Auto, honoring explicit scouts and first-frame Live."""
    extra = getattr(plan, "extra", None) or {}
    explicit = extra.get("gi_freeze_scout_indices") if isinstance(extra, dict) else None
    if explicit is not None:
        frames = [scan._frame_by_index[int(value)] for value in explicit]
    elif freeze_policy == "first_frame":
        frames = [scan.frames[0]]
    else:
        frames = scan.frames
    return tuple(dict.fromkeys(pose for _, pose in _gi_resolvable_poses(plan, scan.integrator, frames)))


def _gi_resolvable_poses(
    plan: ReductionPlan, integrator: Any, frames: Iterable[Frame],
) -> Iterable[tuple[int, _GIExtentPose]]:
    """Use the reduction's per-label projection wavelength and admitted optical energy for each resolved pitch."""
    base_wavelength = float(integrator.wavelength)
    wavelengths = _energy_scan_wavelengths(plan) or {}
    energies, base_energy = _admitted_energies_eV(plan)
    energies = energies or {}
    for frame in frames:
        try:
            angle = _resolve_gi_incident_angle(frame, plan.gi)
        except ValueError:
            continue  # its own reduction handles the unresolved pose
        if np.isfinite(angle):
            label = int(frame.index)
            yield label, (angle, wavelengths.get(label, base_wavelength), energies.get(label, base_energy))


#: The axes whose values cannot leave a range: |q| is not negative, angles stay within one turn (the scout freeze's
#: own clamps, ``freeze_common_axis`` and ``freeze_common_axes_2d``).
_GI_MAGNITUDE_AXES = {("q_total", "radial_range"), ("q_chi", "radial_range")}
_GI_ANGLE_AXES = {("exit_angle", "azimuth_range"), ("exit_angle", "radial_range"), ("exit_angles", "radial_range"),
                  ("exit_angles", "azimuth_range"), ("q_chi", "azimuth_range"), ("q_total", "azimuth_range")}


def _gi_clamped(mode: str, bounds: Mapping[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Each frozen range within its axis's domain (the pixel margin may step past it)."""
    out = {}
    for key, (low, high) in bounds.items():
        if (mode, key) in _GI_MAGNITUDE_AXES:
            low = max(0.0, low)
        elif (mode, key) in _GI_ANGLE_AXES:
            low, high = max(low, -180.0), min(high, 180.0)
        out[key] = (low, high)
    return out


def _gi_axis_unit(p: Integration1DPlan | Integration2DPlan, mode: str, key: str, *,
                  refraction: tuple[float, float] | None, exit_units: Any) -> Any:
    """The unit a GI producer bins one output axis on (its own refracted unit when refraction moves this mode)."""
    from xrd_tools.integrate.gid import _DEFAULT_UNIT_IP, _DEFAULT_UNIT_OOP, refracted_fiber_units  # noqa: PLC0415
    suffix = _gi_suffix(p.unit)
    q_ip = p.extra.get("unit_ip", _DEFAULT_UNIT_IP)
    q_oop = _DEFAULT_UNIT_OOP
    if mode == "qip_qoop":
        q_ip = _qip_qoop_unit(p.unit)
        q_oop = p.extra.get("unit_oop", _DEFAULT_UNIT_OOP)
    radial_unit = _gi_suffix(q_oop) if mode in ("q_oop", "qip_qoop") else suffix
    units = None if refraction is None else refracted_fiber_units(*refraction, radial_unit=radial_unit)
    q_oop = units.q_oop if units is not None else q_oop
    q_total = units.q_total if units is not None else f"qtot_{suffix}"
    chi = units.chi_gi if units is not None else "chigi_deg"
    table = {
        "q_oop": {"azimuth_range": q_oop, "radial_range": q_ip},
        "q_ip": {"radial_range": q_ip, "azimuth_range": q_oop},
        "q_total": {"radial_range": q_total, "azimuth_range": chi},
        "chi_gi": {"azimuth_range": chi, "radial_range": q_total},
        "exit_angle": {"azimuth_range": exit_units[1], "radial_range": exit_units[0]},
        "qip_qoop": {"x_range": q_ip, "y_range": q_oop},
        "q_chi": {"radial_range": q_total, "azimuth_range": chi},
        "exit_angles": {"radial_range": exit_units[0], "azimuth_range": exit_units[1]},
    }
    return table[mode][key]


def _pixel_step(values: np.ndarray, flat_index: int) -> float:
    """The largest coordinate change from one pixel to its four detector neighbours (its own coordinate step)."""
    row, col = np.unravel_index(int(flat_index), values.shape)
    here = float(values[row, col])
    steps = [abs(float(values[r, c]) - here) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
             if 0 <= r < values.shape[0] and 0 <= c < values.shape[1] and np.isfinite(values[r, c])]
    return max(steps, default=0.0)


def gi_admitted_extents(plan: ReductionPlan, integrator: Any, *, mode: str, keys: Iterable[str],
                        poses: Iterable[_GIExtentPose], authored: Mapping[str, tuple[float, float]] | None = None,
                        pixel_margin: bool = True,
                        cancelled: Callable[[], bool] | None = None) -> dict[str, tuple[float, float]]:
    """Each named axis's min and max over the pixels a corrected GI output admits, across ``poses`` (DESIGN §5's frozen
    grid, L4): the producer's own unit (refracted where refraction moves ``mode``), the detector and plan masks, the
    static flat and dark validity, the horizon, and the ``authored`` orthogonal windows (no image is read; the engines
    split no pixel, so centres are binned). With ``pixel_margin`` each end reaches one coordinate step past its
    extreme admitted centre (that pixel's step to its neighbours): the horizon cuts the detector between pixel rows,
    and any change of pose moves the first admitted row by a fraction of a pixel (0.25 to 0.2501 degrees lowers the
    lowest admitted exit angle by 9e-5 degrees), so a grid of bare centres would exclude the next pose's boundary
    pixels; the overreach check compares bare centres against such bounds. A pose with no admitted pixel is skipped;
    none at all refuses. ``cancelled`` is asked before each pose and energy state (``GIFreezeCancelled``)."""
    from xrd_tools.corrections.grazing import physical_exit_from_qoop  # noqa: PLC0415
    from xrd_tools.corrections.optics import optical_constants  # noqa: PLC0415
    from xrd_tools.integrate.detector_mask import mask_with_detector  # noqa: PLC0415
    from xrd_tools.integrate.gid import _fiber_from_integrator, _posed, _xdart_exit_angle_units  # noqa: PLC0415
    import pyFAI.units as U  # noqa: PLC0415
    gi, spec = plan.gi, plan.gi_corrections
    item = plan.integration_2d if mode in ("qip_qoop", "q_chi", "exit_angles") else plan.integration_1d
    keys = tuple(keys)
    shape = tuple(int(n) for n in integrator.detector.shape)
    plan_mask = _cached_mask_for_shape(plan.mask, shape, "ReductionPlan.mask", {})
    for correction in (plan.flat, plan.dark):
        if correction is not None and np.shape(correction) == shape:
            invalid = ~np.isfinite(correction)
            if np.any(invalid):
                plan_mask = invalid if plan_mask is None else plan_mask | invalid
            del invalid
    tilt, orientation = float(gi.tilt_angle), int(gi.sample_orientation)
    found: dict[str, list[float]] = {}
    for angle, wavelength, energy in poses:
        _gi_freeze_check(cancelled)  # the current pose's native calculation finishes; the next one does not start
        refraction = None
        if spec is not None and spec.refraction and mode in _REFRACTED_MODES:
            film = optical_constants(spec.film, energy if energy is not None else 1.239841984e-6 / wavelength)
            refraction = (float(film.delta), float(film.beta))
        theta, tilt_rad = float(np.radians(angle)), float(np.radians(tilt))
        with _PYFAI_COLD_GEOMETRY_LOCK:  # per pose: pyFAI compiles unit formulas when the pose changes
            fi = _fiber_from_integrator(integrator, incident_angle=float(angle), tilt_angle=tilt,
                                        sample_orientation=orientation)
            if fi.wavelength != wavelength:
                fi.wavelength = wavelength
            fi.reset_integrator(theta, tilt_rad, orientation)
            q_oop = np.asarray(fi.array_from_unit(shape, "center", U.get_unit_fiber(
                "qoop_A^-1", incident_angle=theta, tilt_angle=tilt_rad, sample_orientation=orientation),
                scale=True), dtype=np.float64)
            exit_angle = physical_exit_from_qoop(q_oop, theta_rad=theta, tilt_rad=tilt_rad, wavelength_m=wavelength)
            excluded = (exit_angle <= 0.0) | (exit_angle >= np.pi / 2.0)
            del q_oop
            del exit_angle
            base = mask_with_detector(fi, plan_mask)
            if base is not None:
                excluded |= np.asarray(base, dtype=bool)
            exit_units = (_xdart_exit_angle_units(incident_angle=theta, tilt_angle=tilt_rad,
                                                  sample_orientation=orientation, degrees=True)
                          if mode in ("exit_angle", "exit_angles") else (None, None))

            def values(key):
                unit = _gi_axis_unit(item, mode, key, refraction=refraction, exit_units=exit_units)
                unit = (U.get_unit_fiber(unit, incident_angle=theta, tilt_angle=tilt_rad,
                                         sample_orientation=orientation) if isinstance(unit, str)
                        else _posed(unit, theta, tilt_rad, orientation))
                return np.asarray(fi.array_from_unit(shape, "center", unit, scale=True), dtype=np.float64)
            for key, (low, high) in (authored or {}).items():  # an authored window clips as it will
                window = values(key)
                excluded |= ~((window >= float(low)) & (window <= float(high)))
            if not np.any(~excluded):
                continue  # nothing admitted at this pose
            for key in keys:
                axis = values(key)
                admitted = np.where(~excluded & np.isfinite(axis), axis, np.nan)
                if not np.any(np.isfinite(admitted)):
                    continue
                low_at, high_at = int(np.nanargmin(admitted)), int(np.nanargmax(admitted))
                low, high = float(admitted.flat[low_at]), float(admitted.flat[high_at])
                if pixel_margin:
                    low, high = low - _pixel_step(axis, low_at), high + _pixel_step(axis, high_at)
                found.setdefault(key, []).extend((low, high))
    missing = [key for key in keys if key not in found]
    if missing:
        raise GIFreezeError(f"no pixel of the corrected {mode} output is admitted at any of its poses "
                            f"({', '.join(missing)}); check the incidence, the masks and the authored windows")
    return {key: (min(found[key]), max(found[key])) for key in keys}


def _gi_suffix(unit: Any) -> str:
    return "nm^-1" if "nm^-1" in str(unit or "") else "A^-1"


def _replace_integration_1d_range(
    plan: ReductionPlan,
    key: str,
    value: tuple[float, float],
) -> ReductionPlan:
    if plan.integration_1d is None:
        return plan
    if key == "radial_range":
        p1d = replace(plan.integration_1d, radial_range=tuple(map(float, value)))
    elif key == "azimuth_range":
        p1d = replace(plan.integration_1d, azimuth_range=tuple(map(float, value)))
    else:
        return plan
    return replace(plan, integration_1d=p1d)


def _replace_integration_2d_ranges(
    plan: ReductionPlan,
    ranges: dict[str, tuple[float, float]],
) -> ReductionPlan:
    if not ranges or plan.integration_2d is None:
        return plan
    p2d = plan.integration_2d
    extra = dict(p2d.extra)
    kwargs: dict[str, Any] = {}
    for key, value in ranges.items():
        frozen = tuple(map(float, value))
        if key == "x_range":
            extra["x_range"] = frozen
        elif key == "y_range":
            extra["y_range"] = frozen
        elif key == "radial_range":
            kwargs["radial_range"] = frozen
        elif key == "azimuth_range":
            kwargs["azimuth_range"] = frozen
    p2d = replace(p2d, extra=extra, **kwargs)
    return replace(plan, integration_2d=p2d)


# Shared with Stitch's frame workers: one lock for all pyFAI numexpr work in the process.
_PYFAI_COLD_GEOMETRY_LOCK = PYFAI_NUMEXPR_LOCK

#: Radial units that do not depend on the X-ray energy (maintainer, 2026-10-10: "2θ never needs one energy").
_ENERGY_FREE_UNITS = frozenset({"2th_deg", "2th_rad", "r_mm", "r_m"})
_Q_UNITS = frozenset({"q_nm^-1", "q_a^-1"})
#: plan.extra key: an energy scan's common q range per dimension, applied as each frame is
#: integrated (as COMPANION_RANGES_2D is), so the recorded integration settings stay the
#: user's and Reintegrate derives the same grid from the persisted energies.
ENERGY_SCAN_Q_RANGES = "energy_scan_q_ranges"


def _energy_scan_wavelengths(plan: ReductionPlan) -> dict[int, float] | None:
    """An energy scan's own wavelength (m) for each frame label its energy selection lists, or None.

    None also when nothing the plan integrates depends on the energy: a standard plan in 2θ keeps one
    integrator for every frame.
    """
    selection = (getattr(plan, "extra", None) or {}).get("energy_selection")
    if not isinstance(selection, Mapping) or "frame_energies_eV" not in selection:
        return None
    if plan.gi is None and all(
        str(item.unit or "").lower() in _ENERGY_FREE_UNITS
        for item in (plan.integration_1d, plan.integration_2d) if item is not None
    ):
        return None
    from xrd_tools.core.energy import energy_eV_to_wavelength_m
    return {
        int(label): energy_eV_to_wavelength_m(float(energy))
        for label, energy in zip(selection["frame_labels"], selection["frame_energies_eV"], strict=True)
    }


def _freeze_energy_scan_q_grid(plan: ReductionPlan, integrator: Any, poni: Any = None) -> ReductionPlan:
    """Give a standard energy scan in q one radial range, so that every frame, reduced at its own energy, shares
    one grid: from the lowest energy's lowest q to the highest energy's highest q over every pixel's extent
    (centre ± delta). A range the plan sets is kept, 2θ needs none, and the writer's common-axis check is
    unchanged (maintainer, 2026-10-10: "q needs each frame reduced at its own energy on a common grid").
    The ranges go to ``plan.extra[ENERGY_SCAN_Q_RANGES]``. Without an accepted integrator, one is built from
    *poni* only when there is a grid to compute."""
    wavelengths = _energy_scan_wavelengths(plan)
    if wavelengths is None or plan.gi is not None:
        return plan
    targets = {}
    for key, item in (("1d", plan.integration_1d), ("2d", plan.integration_2d)):
        if item is None or key == "1d" and standard_chi_profile(plan):
            continue  # a chi profile's axis is the azimuth; its q band is the user's
        unit = str(item.unit or "").lower()
        if unit in _ENERGY_FREE_UNITS:
            continue
        if unit not in _Q_UNITS:
            raise ValueError(f"an energy scan is reduced in q or 2θ, not {item.unit}")
        if item.radial_range is None:
            targets[key] = str(item.unit)  # pyFAI's unit names are case-sensitive
    if not targets:
        return plan
    if integrator is None:
        integrator = poni_to_integrator(poni)
    shape = getattr(getattr(integrator, "detector", None), "shape", None)
    if shape is None:
        raise ValueError("an energy scan needs its detector's shape to share one q grid")
    from xrd_tools.integrate.calibration import _clone_integrator_preserving_calibration
    clone = _clone_integrator_preserving_calibration(integrator)
    ranges = {}
    with _PYFAI_COLD_GEOMETRY_LOCK:
        for unit in sorted(set(targets.values())):
            lows, highs = [], []
            for wavelength in (max(wavelengths.values()), min(wavelengths.values())):
                clone.wavelength = wavelength
                centre = clone.array_from_unit(shape, "center", unit, scale=True)
                delta = clone.array_from_unit(shape, "delta", unit, scale=True)
                lows.append(float(np.min(centre - delta)))
                highs.append(float(np.max(centre + delta)))
            ranges[unit] = (max(0.0, min(lows)), max(highs))
    return replace(plan, extra={
        **plan.extra, ENERGY_SCAN_Q_RANGES: {key: ranges[unit] for key, unit in targets.items()},
    })


class EnergyGridWidened(Exception):
    """An Append's new frames widen the common q grid its energy scan was reduced on (``energy_scan_grid_changes``):
    they cannot extend its one stack, whose axis is that grid."""


def energy_scan_grid_changes(plan: ReductionPlan, previous_selection: Any, integrator: Any = None,
                             poni: Any = None) -> bool:
    """Whether ``plan`` reduces its energy scan on a common q grid other than the one frames reduced under
    ``previous_selection`` (an output's saved energy selection) were: the grid spans the lowest and highest energies
    the selection lists (``_freeze_energy_scan_q_grid``), so a frame beyond the earlier span, or an output reduced at
    one energy, needs another; 2θ, GI or a range the user set never does."""
    current = (_freeze_energy_scan_q_grid(plan, integrator, poni).extra or {}).get(ENERGY_SCAN_Q_RANGES)
    if current is None:
        return False
    earlier = replace(plan, extra={**(plan.extra or {}), "energy_selection": previous_selection})
    return (_freeze_energy_scan_q_grid(earlier, integrator, poni).extra or {}).get(ENERGY_SCAN_Q_RANGES) != current


def _on_energy_scan_grid(item: Any, grid: Mapping[str, Any] | None, key: str) -> Any:
    """One integration on its energy scan's common q range (``_freeze_energy_scan_q_grid``)."""
    if not grid or item is None or key not in grid:
        return item
    return replace(item, radial_range=tuple(map(float, grid[key])))


#: A large detector's tables take seconds to build per worker (beamline 2026-10-23, Rayonix 4096^2 at 1-D 2000 and
#: 2-D 1000x500: 2.17 GB, ~8 s to build against ~0.85 s to integrate a frame on that PC), so a short series is faster
#: and steadier on the workers whose tables are already built: Cores 1 beat Cores 4 on its 3-5 frame scans.
_LARGE_TABLE_BYTES = 1 << 30
_LARGE_DETECTOR_PIXELS = 8_000_000
_FRAMES_PER_COLD_WORKER = 16


def _series_workers(granted: int, frames: int, warm: int, table_bytes: int, pixels: int,
                    remaining: int | None = None) -> int:
    """Workers a Standard series starts: all it was granted when its tables are cheap; when they are large (measured,
    or before that a large detector), the workers whose tables are built, at least one, plus one more per
    ``_FRAMES_PER_COLD_WORKER`` frames. A finite Run census may fund one extra cold worker across short series."""
    large = table_bytes >= _LARGE_TABLE_BYTES if table_bytes else pixels >= _LARGE_DETECTOR_PIXELS
    if not large:
        return granted
    workers = max(1, min(granted, max(1, warm) + frames // _FRAMES_PER_COLD_WORKER))
    if type(remaining) is int and remaining >= _FRAMES_PER_COLD_WORKER and warm < granted:
        workers = min(granted, workers + 1)
    return workers


class WarmIntegrators:
    """A Run's store of worker integrators whose pyFAI tables are built.

    Each series builds a new integrator and each worker deep-copies it, and pyFAI's deepcopy drops the tables, so
    without this store every worker of every series rebuilds them (seconds for a large detector, against a fraction
    of a second to integrate a frame). A worker borrows one under an exact key and gives it back once its session's
    workers have all stopped, or (GI) as soon as its next frame needs another incident angle; a borrowed integrator is
    never in the store, so no two workers share one.

    A key is (role, size family, exact state, incident angle): the role is "standard", "fiber", or "scout" for the GI
    freeze; the size family (detector, image shape, methods and point counts, but no ranges or angle) prices a build
    by the largest tables measured for it; the angle is None outside GI. Least recently used first, the store drops
    idle integrators beyond
    ``KEYS_PER_ROLE`` keys per role, ``limit`` (the granted workers) per key, and table bytes, idle and in use, beyond
    ``allowance`` (from the Run's memory plan, ``warm_integrator_allowance``). With no extra allowance it keeps
    only each role's most recently returned key; a positive byte allowance is strict for idle retention. A build
    of a family whose size is still unknown first drops every idle integrator.
    """

    KEYS_PER_ROLE = 8

    def __init__(self, limit: int, allowance: int = 0) -> None:
        self._limit = max(1, int(limit))
        self._allowance = max(0, int(allowance))
        self._lock = threading.Lock()
        self._idle: dict[Any, list[tuple[Any, int]]] = {}  # key -> [(integrator, table bytes)], least recent first
        self._recent: dict[Any, Any] = {}  # role -> its most recently returned key
        self._sizes: dict[Any, int] = {}  # family -> the largest table bytes measured for it
        self._lent: dict[Any, int] = {}  # family -> integrators lent or being built

    def fit(self, limit: int, allowance: int | None = None) -> None:
        """Bound the store by the current session's granted workers and, from the Run's memory plan, its bytes."""
        with self._lock:
            self._limit = max(1, int(limit))
            if allowance is not None:
                self._allowance = max(0, int(allowance))
            for entries in self._idle.values():
                del entries[: max(0, len(entries) - self._limit)]
            self._trim()

    def borrow(self, key: Any) -> Any:
        """One integrator built under ``key``, no longer in the store, or None to build one: idle integrators then
        make room for its family's measured size, or all go when that size is not yet known."""
        family = key[:2]
        with self._lock:
            self._lent[family] = self._lent.get(family, 0) + 1
            entries = self._idle.get(key)
            if entries:
                integrator, _size = entries.pop()
                if not entries:
                    del self._idle[key]
                return integrator
            if family in self._sizes:
                self._trim(spare=True)
            else:
                self._idle.clear()
            logger.debug(
                "[WARM-TABLES] %s build: family size %s B, %d B idle after room is made, %d B allowed",
                key[0], self._sizes.get(family), sum(size for entries in self._idle.values() for _, size in entries),
                self._allowance,
            )
            return None

    def idle_for(self, key: Any) -> tuple[int, int]:
        """(Idle integrators built under exactly ``key``, its family's measured table bytes, or 0 when it has not
        been measured): what a series under that key starts warm, and what a cold start costs."""
        with self._lock:
            return len(self._idle.get(key, ())), self._sizes.get(key[:2], 0)

    def keep_for_next_run(self) -> None:
        """A Run is over: keep the idle integrators under each role's most recently returned key, within the
        allowance, so the next Run's first series needs no build when nothing changed (its series then fit the store
        to their own plan); drop the rest."""
        with self._lock:
            latest = set(self._recent.values())
            for key in list(self._idle):
                if key not in latest:
                    del self._idle[key]
            self._trim()

    def give_back(self, key: Any, integrator: Any) -> None:
        """Keep ``integrator``, borrowed or built under ``key``, for its next borrower, within the store's bounds."""
        size = _table_bytes(integrator)
        family = key[:2]
        with self._lock:
            self._release(family)
            if not size and self._allowance:
                return  # unmeasurable tables cannot spend a positive retention allowance
            if size:  # a size of 0 says nothing: the family stays unknown, so its builds still clear idle ones
                self._sizes[family] = max(size, self._sizes.get(family, 0))
            entries = self._idle.pop(key, [])
            if len(entries) < self._limit:
                entries.append((integrator, size))
            self._idle[key] = entries  # now the most recently used key
            self._recent[key[0]] = key
            keys = [item for item in self._idle if item[0] == key[0]]
            for stale in keys[: max(0, len(keys) - self.KEYS_PER_ROLE)]:
                del self._idle[stale]
            self._trim()

    def release(self, key: Any) -> None:
        """An integrator borrowed or built under ``key`` will not come back (its session failed or stopped early)."""
        with self._lock:
            self._release(key[:2])

    def reserve_unpriceable(self, family: Any, workers: int) -> bool:
        """Reserve a previously measured family price while unkeyed workers are active."""
        with self._lock:
            if family not in self._sizes:
                return False
            self._lent[family] = self._lent.get(family, 0) + max(1, int(workers))
            self._trim(spare=True)
            return True

    def release_reservation(self, family: Any, workers: int) -> None:
        """Release an unpriceable worker reserve when its provider has stopped."""
        with self._lock:
            count = max(1, int(workers))
            lent = self._lent.get(family, 0)
            if lent > count:
                self._lent[family] = lent - count
            else:
                self._lent.pop(family, None)
            self._trim()

    def clear(self) -> None:
        with self._lock:
            self._idle.clear()
            self._recent.clear()

    def __len__(self) -> int:
        with self._lock:
            return sum(len(entries) for entries in self._idle.values())

    def _release(self, family: Any) -> None:
        count = self._lent.get(family, 0) - 1
        if count > 0:
            self._lent[family] = count
        else:
            self._lent.pop(family, None)

    def _trim(self, *, spare: bool = False) -> None:
        """Drop idle integrators over the allowance. Only the zero-extra-allowance legacy path keeps each role's
        most recent key, unless ``spare`` (a build is about to need the room)."""
        unknown = any(family not in self._sizes for family in self._lent)
        lent = sum(self._sizes.get(family, 0) * count for family, count in self._lent.items())
        idle = sum(size for entries in self._idle.values() for _, size in entries)
        for key in list(self._idle):
            if self._allowance and not unknown and idle + lent <= self._allowance:
                return  # (with no allowance, only the most recent keys stay, and nothing stays for a build)
            if not self._allowance and not spare and self._recent.get(key[0]) == key:
                continue
            idle -= sum(size for _, size in self._idle.pop(key))


def _table_bytes(integrator: Any) -> int:
    """Bytes of the arrays a pyFAI integrator holds in its engines (CSR data, indices and pointers included) and in
    its geometry caches, each backing buffer counted once. Measured against RSS: a GI histogram integrator within 7%,
    a CSR one about 17% over."""
    seen: set[int] = set()
    total = 0

    def walk(value: Any, depth: int) -> None:
        nonlocal total
        if depth > 6 or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            base = value
            while isinstance(base.base, np.ndarray):
                base = base.base
            if id(base) not in seen or base is value:
                seen.add(id(base))
                total += base.nbytes
            return
        if isinstance(value, Mapping):
            items = value.values()
        elif isinstance(value, (list, tuple)):
            items = value
        else:
            items = list(getattr(value, "__dict__", {}).values())
            for name in ("data", "indices", "indptr", "lut", "_data", "_indices", "_indptr", "_lut"):
                try:
                    items.append(getattr(value, name))
                except Exception:
                    pass
        for item in items:
            walk(item, depth + 1)

    walk(getattr(integrator, "engines", {}), 0)
    walk(getattr(integrator, "_cached_array", {}), 0)
    return total


def _bound_detector_mask(detector_mask: Any, run_mask: np.ndarray | None) -> np.ndarray | None:
    """The mask ``standard_with_run_mask`` binds into a worker integrator's detector."""
    if detector_mask is not None:
        detector_mask = np.asarray(detector_mask, dtype=bool)
        return detector_mask if run_mask is None else np.logical_or(run_mask, detector_mask)
    return None if run_mask is None else np.asarray(run_mask, dtype=bool)


def _plain(value: Any) -> Any:
    """``value`` as an exact, hashable key part; TypeError for an array or object a key cannot hold exactly."""
    if value is None or isinstance(value, (bool, int, float, str, Enum)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return tuple(_plain(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(sorted((str(name), _plain(item)) for name, item in value.items()))
    raise TypeError(f"no exact key part for {type(value).__name__}")


def _plain_fields(item: Any, *, skip: frozenset[str] = frozenset()) -> tuple[Any, ...] | None:
    return None if item is None else tuple((part.name, _plain(getattr(item, part.name)))
                                           for part in dataclasses.fields(item) if part.name not in skip)


#: Settings that change which bins a table maps to, not how large it is: a build's size family leaves them out.
_RANGE_SETTINGS = frozenset(("radial_range", "azimuth_range", "azimuth_offset", "extra", "incident_angle"))


def _warm_integrator_size_family(ai: Any, shape: tuple[int, ...], plan: ReductionPlan) -> tuple[Any, ...] | None:
    """Existing conservative table-price family, independent of exact reuse eligibility."""
    try:
        detector = ai.detector
        return (type(detector).__qualname__, shape,
                tuple(_plain_fields(item, skip=_RANGE_SETTINGS)
                      for item in (plan.integration_1d, plan.integration_2d, plan.gi)))
    except (AttributeError, TypeError, ValueError):
        return None


def _warm_integrator_key(
    role: str, ai: Any, bound_mask: np.ndarray | None, shape: tuple[int, ...], plan: ReductionPlan,
    *, angle: float | None = None,
) -> tuple[Any, ...] | None:
    """What makes a worker integrator's tables reusable, all exact: its role, the integrator's and its detector's
    own state (pyFAI's ``_IMMUTABLE_ATTRS``: geometry, wavelength, chi discontinuity, solid-angle and transmission
    settings; pixel size, binning, orientation, mask and correction checksums), the detector configuration (its sensor
    included) and the sensor parallax configuration, the image shape, the run-constant mask, the plan's integration
    and GI settings, and last the GI incident angle. None (no reuse) for what the key cannot hold: a spline, the
    detector's own flat field, dark current or pixel corners, or a setting that is not a plain value."""
    try:
        detector = ai.detector
        if (detector.spline is not None or detector.flatfield is not None or detector.darkcurrent is not None
                or detector._pixel_corners is not None):
            return None
        parallax = getattr(ai, "parallax", None)
        state = (
            role,
            type(ai).__qualname__,
            tuple((name, _plain(getattr(ai, name))) for name in type(ai)._IMMUTABLE_ATTRS),
            type(detector).__qualname__,
            tuple((name, _plain(getattr(detector, name))) for name in type(detector)._IMMUTABLE_ATTRS),
            _plain(detector.get_config()),
            None if parallax is None else _plain(parallax.get_config()),
            tuple(_plain_fields(item) for item in (plan.integration_1d, plan.integration_2d, plan.gi)),
        )
        size_family = _warm_integrator_size_family(ai, shape, plan)
        if size_family is None:
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    mask = None if bound_mask is None else hashlib.blake2b(
        np.packbits(bound_mask).tobytes(), digest_size=16).hexdigest()
    return (role, size_family, (*state, shape, mask), None if angle is None else float(angle))


class _ReductionIntegratorProvider:
    """Per-thread integrator cache for executor-backed reductions."""

    def __init__(
        self,
        *,
        scan: Scan,
        plan: ReductionPlan,
        ai: Any,
        fi: Any,
        initial_incident_angle: float | None,
        support: Any = None,
        reuse: WarmIntegrators | None = None,
        role: str = "fiber",
    ) -> None:
        self.scan = scan
        self.plan = plan
        self.ai = ai
        self.fi = fi
        self.initial_incident_angle = initial_incident_angle
        #: The Run's angular support capture (one per Run, shared by every worker), or None.
        self.support = support
        #: The Run's store of built worker integrators (``WarmIntegrators``), or None to build them per session.
        self.reuse = reuse
        self._bound: list[tuple[Any, Any]] = []  # (key, integrator): what this session gives back to ``reuse``
        self._bound_lock = threading.Lock()
        self._reuse_closed = False
        self._reuse_keys: dict[tuple[int, int], tuple[Any, Any]] = {}  # shape -> (Run mask, key)
        self._fiber_role = role  # "fiber" for a session's workers, "scout" for the GI freeze's own integrators
        self._fiber_keys: dict[tuple[int, ...], tuple[Any, Any]] = {}  # shape -> (Run mask, key without its angle)
        self._unpriceable_reserves: dict[Any, int] = {}
        self._local = threading.local()
        self._owner_thread = threading.get_ident()
        # An energy scan reduces each frame at its own wavelength on a private integrator;
        # a frame its energies do not list takes the representative (base) wavelength.
        self._frame_wavelengths = _energy_scan_wavelengths(plan)
        self._admitted_energies, self._base_energy_eV = _admitted_energies_eV(plan)
        self._base_wavelength = None
        if self._frame_wavelengths is not None:
            base = getattr(ai, "wavelength", None) or getattr(scan.poni, "wavelength", None)
            self._base_wavelength = None if base is None else float(base)
        if reuse is not None and (self._frame_wavelengths is not None or ai is None):
            reuse.clear()

    def _new_standard(self) -> Any:
        """Build one private standard integrator from the accepted calibration."""
        if self.ai is not None:
            from xrd_tools.integrate.calibration import (
                _clone_integrator_preserving_calibration,
            )
            return _clone_integrator_preserving_calibration(self.ai)
        return poni_to_integrator(self.scan.poni)

    def standard(self) -> Any:
        local_ai = getattr(self._local, "ai", None)
        if local_ai is not None:
            return local_ai
        if self._frame_wavelengths is None:
            if self.scan.poni is None:
                return self.ai
            if threading.get_ident() == self._owner_thread and self.ai is not None:
                return self.ai
        # Per-worker AI (pyFAI AIs aren't safe to share across threads).  An energy
        # scan's frames each set their own wavelength, so even the owner thread
        # never shares the accepted base integrator then.
        # Deep-copy the base integrator instead of rebuilding from scan.poni:
        # a PONI cannot recover an unnamed detector's pixel size.
        ai = self._new_standard()
        self._local.ai = ai
        return ai

    def alternate(self, ai: Any, frame: Frame, shape: tuple[int, ...]) -> Any:
        """``ai`` with its chi discontinuity at zero: one per worker and standard integrator.

        Cloned from the integrator the frame already uses (calibration, bound mask, energy), it
        then follows each frame's energy as that one does; ``ai`` itself is never changed.
        """
        cached = getattr(self._local, "alternate", None)
        if cached is None or cached[0] is not ai:
            from xrd_tools.integrate.calibration import _clone_integrator_preserving_calibration
            with _PYFAI_COLD_GEOMETRY_LOCK:
                clone = _clone_integrator_preserving_calibration(ai)
                clone.setChiDiscAtZero()
                clone.reset_engines(collect_garbage=False)
                self._warm_standard_centers(clone, (int(shape[0]), int(shape[1])))
            cached = self._local.alternate = (ai, clone)
        self.at_frame_energy(cached[1], frame, shape, warm=True)
        return cached[1]

    def _unbound_standard(self) -> Any:
        """Discard an optional bound clone and return the established AI path."""
        for name in ("ai", "run_mask_binding", "alternate"):
            try:
                delattr(self._local, name)
            except AttributeError:
                pass
        return self.standard()

    def _retain_unbound_standard(
        self,
        ai: Any,
        run_mask: np.ndarray | None,
        shape: tuple[int, int],
    ) -> tuple[Any, bool]:
        """Cache a negative admission without rebuilding on every frame."""
        self._local.ai = ai
        self._local.run_mask_binding = (run_mask, shape, False)
        self._local.alternate = None
        return ai, False

    def _warm_standard_centers(
        self,
        ai: Any,
        shape: tuple[int, int],
    ) -> None:
        """Populate numexpr-backed pyFAI center arrays before parallel use.

        numexpr 2.14 no longer serializes concurrent ``evaluate`` calls.  A
        cold, mask-bound pyFAI integrator reaches that global interpreter while
        building its radial and azimuthal geometry.  Worker-local integrators
        still provide the scientific isolation; this small process-wide lock
        covers only their one-time geometry construction.
        """
        for unit in self._standard_units():
            ai.array_from_unit(shape, "center", unit, scale=False)

    def _standard_units(self) -> tuple[str, ...]:
        """The radial and azimuthal units the plan's standard integrations use."""
        units: list[str] = []
        one_d = getattr(self.plan, "integration_1d", None)
        if one_d is not None:
            if str(one_d.unit or "").lower() == "chi_deg":
                units.extend(("q_A^-1", "chi_deg"))
            else:
                units.append(one_d.unit)
                if one_d.azimuth_range is not None:
                    units.append("chi_deg")
        two_d = getattr(self.plan, "integration_2d", None)
        if two_d is not None:
            units.extend((two_d.unit, "chi_deg"))
        return tuple(dict.fromkeys(units))

    def _reuse_key(self, run_mask: np.ndarray | None, shape: tuple[int, int]) -> tuple[Any, ...] | None:
        """The key this session's bound worker integrators are kept under in the Run's store, or None (no reuse):
        only for a standard integration at one wavelength, cloned from an accepted integrator. Computed once per
        shape (a session's Run mask is one object per shape), under ``_PYFAI_COLD_GEOMETRY_LOCK`` (it reads the
        accepted integrator's detector mask)."""
        if self.reuse is None or self._reuse_closed or self.ai is None or self._frame_wavelengths is not None:
            return None
        cached = self._reuse_keys.get(shape)
        if cached is not None and cached[0] is run_mask:
            return cached[1]
        try:
            bound_mask = _bound_detector_mask(self.ai.detector.mask, run_mask)
        except (AttributeError, TypeError, ValueError):
            key = None
        else:
            key = _warm_integrator_key("standard", self.ai, bound_mask, shape, self.plan)
        self._reuse_keys[shape] = (run_mask, key)
        if key is None:
            self._preserve_known_family_or_clear("standard", shape)
        return key

    def _preserve_known_family_or_clear(self, role: str, shape: tuple[int, ...]) -> None:
        """Keep priced idle tables only after reserving this provider's active unkeyed workers."""
        if self.reuse is None:
            return
        size_family = _warm_integrator_size_family(self.ai, shape, self.plan)
        family = None if size_family is None else (role, size_family)
        with self._bound_lock:
            if self._reuse_closed:
                return
            if family is None:
                self.reuse.clear()
                return
            if family in self._unpriceable_reserves:
                return
            workers = self.reuse._limit
            if self.reuse.reserve_unpriceable(family, workers):
                self._unpriceable_reserves[family] = workers
            else:
                self.reuse.clear()

    def _release_unpriceable_reserves(self) -> None:
        with self._bound_lock:
            if self.reuse is None:
                self._unpriceable_reserves.clear()
                return
            reserves, self._unpriceable_reserves = tuple(self._unpriceable_reserves.items()), {}
            for family, workers in reserves:
                self.reuse.release_reservation(family, workers)

    def _decline_reuse(self) -> None:
        """Stop admitting loans while keeping any active-family reserve until final provider cleanup."""
        self._forget_thread()
        with self._bound_lock:
            self._reuse_closed = True
            bound, self._bound = self._bound, []
        if self.reuse is not None:
            for key, _ai in bound:
                self.reuse.release(key)

    def discard(self) -> None:
        """Drop failed-session references, including any worker finishing after a timeout; their reservations in the
        Run's store end with them."""
        self._decline_reuse()
        self._release_unpriceable_reserves()

    def _track(self, key: Any, ai: Any) -> bool:
        """Record ``ai``, borrowed or built under ``key``, for give-back; False (its reservation released) once this
        session was discarded."""
        with self._bound_lock:
            if not self._reuse_closed:
                self._bound.append((key, ai))
                return True
        self.reuse.release(key)
        return False

    def _settle_early(self, key: Any, ai: Any, *, done: bool) -> None:
        """One worker's GI integrator before it takes another angle's: back to the store if its frame succeeded,
        else dropped. Nothing if this session was discarded meanwhile (its reservation already released)."""
        with self._bound_lock:
            index = next((at for at, (_key, held) in enumerate(self._bound) if held is ai), None)
            if index is None:
                return
            del self._bound[index]
            # Discard must not close/clear the Run between ownership removal and return.
            if done:
                self.reuse.give_back(key, ai)
            else:
                self.reuse.release(key)

    def _forget_thread(self) -> None:
        """Drop the calling thread's own references (the GI scout's setup thread) before its integrators move."""
        for name in ("ai", "fi", "fi_key", "fi_done", "run_mask_binding", "alternate"):
            self._local.__dict__.pop(name, None)

    def give_back(self) -> None:
        """Hand this session's bound worker integrators to the Run's store, once its workers have all stopped."""
        self._forget_thread()
        with self._bound_lock:
            bound, self._bound = self._bound, []
        if self.reuse is not None:
            for key, ai in bound:
                self.reuse.give_back(key, ai)
        self._release_unpriceable_reserves()

    def standard_with_run_mask(
        self,
        run_mask: np.ndarray | None,
        image_shape: tuple[int, int],
    ) -> tuple[Any, bool]:
        """Return a private AI with a run-constant mask bound to its detector.

        The boolean reports whether the caller may pass ``mask=None`` and let
        pyFAI use the detector's cached mask checksum. Binding is deliberately
        optional: unsupported/fake integrators and shape changes fall back to
        the established explicit-mask path without mutating the accepted base
        integrator owned by ``Scan``.
        """
        shape = (int(image_shape[0]), int(image_shape[1]))
        cached = getattr(self._local, "run_mask_binding", None)
        if (
            cached is not None
            and cached[0] is run_mask
            and cached[1] == shape
        ):
            return self._local.ai, bool(cached[2])

        # Rejected custom AIs keep the exact identity/state semantics of the
        # established provider path (not an opportunistic clone on the owner).
        if self.ai is not None and not _stock_pyfai_detector_mask_semantics(
            self.ai,
            shape,
        ):
            if self.reuse is not None:
                self._preserve_known_family_or_clear("standard", shape)
            return self._retain_unbound_standard(
                self._unbound_standard(),
                run_mask,
                shape,
            )

        with _PYFAI_COLD_GEOMETRY_LOCK:
            key = self._reuse_key(run_mask, shape)
            # one the Run already built (mask bound, tables in place) under this exact key, else a new one
            ai = None if key is None else self.reuse.borrow(key)
            settled = ai is not None or key is None  # a borrowed integrator, or no reservation to return
            try:
                if ai is None:
                    ai = self._new_standard()
                    if not _stock_pyfai_detector_mask_semantics(ai, shape):
                        unbound = ai if self.ai is None else self._unbound_standard()
                        return self._retain_unbound_standard(unbound, run_mask, shape)
                    detector = ai.detector
                    bound_mask = _bound_detector_mask(detector.mask, run_mask)
                    if run_mask is not None:
                        detector.mask = bound_mask
                    ai.reset_engines(collect_garbage=False)
                    if run_mask is not None:
                        admitted = np.asarray(detector.mask, dtype=bool)
                        if (
                            admitted.shape != shape
                            or not np.array_equal(admitted, bound_mask)
                        ):
                            unbound = self._unbound_standard()
                            return self._retain_unbound_standard(
                                unbound,
                                run_mask,
                                shape,
                            )
                    self._warm_standard_centers(ai, shape)
                settled = True
            except (AttributeError, TypeError, ValueError):
                unbound = self._unbound_standard()
                return self._retain_unbound_standard(unbound, run_mask, shape)
            finally:
                if not settled:
                    self.reuse.release(key)  # the build failed or fell back to the unbound path

        if key is not None:
            self._track(key, ai)
        self._local.ai = ai
        self._local.run_mask_binding = (run_mask, shape, True)
        self._local.alternate = None  # a new binding retires the previous alternate
        return ai, True

    def at_frame_energy(
        self, integrator: Any, frame: Frame, shape: tuple[int, ...], *, warm: bool,
    ) -> None:
        """Set an energy scan frame's own wavelength on this thread's private integrator.

        A frame the scan's energies do not list (one appended later) takes the
        representative energy. pyFAI's wavelength setter resets the geometry, so a
        standard integrator's arrays that pyFAI builds with numexpr (centres, pixel
        extents and polarization) are rebuilt under the lock, as at its first binding,
        rather than inside every worker's integration.
        """
        wavelengths = self._frame_wavelengths
        if wavelengths is None or integrator is None:
            return
        wavelength = wavelengths.get(int(frame.index), self._base_wavelength)
        if wavelength is None or float(integrator.wavelength) == wavelength:
            return
        with _PYFAI_COLD_GEOMETRY_LOCK:
            integrator.wavelength = wavelength
            if warm:
                frame_shape = (int(shape[0]), int(shape[1]))
                self._warm_standard_centers(integrator, frame_shape)
                for unit in self._standard_units():
                    integrator.array_from_unit(frame_shape, "delta", unit, scale=False)
                for factor in {item.polarization_factor for item in (self.plan.integration_1d,
                                                                     self.plan.integration_2d)
                               if item is not None and item.polarization_factor is not None}:
                    integrator.polarization(frame_shape, factor, with_checksum=True)

    def _fiber_key(self, angle: float, run_mask: np.ndarray | None, shape: tuple[int, ...]) -> tuple[Any, ...] | None:
        """The key of this thread's GI integrator for a frame at ``angle``, or None (no reuse): an energy scan, a
        caller's accepted fiber integrator, or what the key cannot hold. All but the angle is computed once per shape,
        under ``_PYFAI_COLD_GEOMETRY_LOCK`` (it reads the accepted integrator's detector mask)."""
        if (self.reuse is None or self._reuse_closed or self._frame_wavelengths is not None or self.fi is not None
                or self.ai is None):
            return None
        cached = self._fiber_keys.get(shape)
        if cached is None or cached[0] is not run_mask:
            with _PYFAI_COLD_GEOMETRY_LOCK:
                try:
                    bound_mask = _bound_detector_mask(self.ai.detector.mask, run_mask)
                except (AttributeError, TypeError, ValueError):
                    base = None
                else:
                    base = _warm_integrator_key(self._fiber_role, self.ai, bound_mask, shape, self.plan)
            cached = self._fiber_keys[shape] = (run_mask, base)
            if base is None:
                self._preserve_known_family_or_clear(self._fiber_role, shape)
        return None if cached[1] is None else (*cached[1][:-1], float(angle))

    def fiber_done(self) -> None:
        """This thread's frame finished every GI integration: its integrator may go back to the store."""
        self._local.fi_done = True

    def admitted_energy_eV(self, label: int) -> float | None:
        """A frame's admitted acquisition energy in eV, or None without an energy selection (see
        ``_frame_admitted_energy_eV``)."""
        if self._admitted_energies is not None:
            return self._admitted_energies.get(int(label), self._base_energy_eV)
        return self._base_energy_eV

    def gi_terms(self, spec: Any, fi: Any, incident_angle: float, gi: Any, shape: tuple[int, ...], *,
                 energy_eV: float | None = None) -> Any:
        """This thread's GI correction terms for a frame (GI-CORRECTIONS-1222): an LRU of one, keyed by the frame's
        exact geometry identity, pose, wavelength, spec and shape; independent of the warm-integrator key, so an
        integrator without one still reuses. An unprovable geometry identity rebuilds every frame."""
        key = _gi_terms_key(spec, fi, incident_angle, gi, shape, energy_eV)
        held = getattr(self._local, "gi_terms", None)
        if key is not None and held is not None and held[0] == key:
            return held[1]
        self._local.gi_terms = None  # the old entry goes before the build: one entry plus the build at peak
        terms = _build_gi_terms(spec, fi, incident_angle, gi, shape, role=self._fiber_role, energy_eV=energy_eV)
        if key is not None:
            self._local.gi_terms = (key, terms, {})
        return terms

    def gi_composed_flat(self, terms: Any, user_flat: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """The transient corrected flat (user flat x G, or G) and its weight faults, cached with the held terms."""
        from xrd_tools.corrections.grazing import corrected_weight_faults  # noqa: PLC0415
        held = getattr(self._local, "gi_terms", None)
        cache = held[2] if held is not None and held[1] is terms else None
        token = None if user_flat is None else id(user_flat)
        if cache is not None and token in cache and cache[token][0] is user_flat:
            return cache[token][1], cache[token][2]
        # pyFAI's compiled kernels refuse a read-only buffer: G alone is passed as a writeable copy
        composed = (np.array(terms.optical, dtype=np.float32, copy=True) if user_flat is None
                    else np.asarray(user_flat, dtype=np.float64) * terms.optical)
        faults = corrected_weight_faults(user_flat, composed)
        if cache is not None:
            cache.clear()
            cache[token] = (user_flat, composed, faults)
        return composed, faults

    def fiber(
        self,
        incident_angle: float | None = None,
        run_mask: np.ndarray | None = None,
        shape: tuple[int, ...] | None = None,
        *,
        static_mask: bool = True,
    ) -> Any:
        """This thread's GI integrator for a frame at ``incident_angle``. With the Run's store, each angle keeps its
        own: a worker whose next frame needs another angle gives its current one back (if that frame succeeded,
        ``fiber_done``) and borrows that angle's. Without it, one per thread, and pyFAI rebuilds on an angle change."""
        if self.scan.poni is None:
            return self.fi
        if (threading.get_ident() == self._owner_thread and self.fi is not None
                and self._frame_wavelengths is None):
            return self.fi  # the scan's own accepted integrator: never lent to the store
        if not static_mask and self.reuse is not None:
            # This provider cannot price dynamic-mask builds: decline its loans for
            # the rest of the series, including returns from other active workers.
            if shape is not None:
                self._preserve_known_family_or_clear(self._fiber_role, shape)
            else:
                self.reuse.clear()
            self._decline_reuse()
        key = (self._fiber_key(incident_angle, run_mask, shape)
               if static_mask and incident_angle is not None and shape is not None else None)
        fi = getattr(self._local, "fi", None)
        held = getattr(self._local, "fi_key", None)
        if fi is not None:
            if key == held and (held is None or getattr(self._local, "fi_done", False)):
                self._local.fi_done = False
                return fi
            self._local.fi = self._local.fi_key = None  # no longer this thread's before another worker can borrow it
            if held is not None:
                self._settle_early(held, fi, done=getattr(self._local, "fi_done", False))
        fi = None if key is None else self.reuse.borrow(key)
        if fi is None:
            gi = self.plan.gi
            if gi is None:
                if key is not None:
                    self.reuse.release(key)
                return None
            try:
                fi = self._new_fiber(gi)
            except BaseException:
                if key is not None:
                    self.reuse.release(key)  # the build failed: its reservation goes with it
                raise
        if key is not None and not self._track(key, fi):
            key = None
        self._local.fi, self._local.fi_key, self._local.fi_done = fi, key, False
        return fi

    def _new_fiber(self, gi: Any) -> Any:
        """Build one private GI integrator from the accepted calibration."""
        accepted = self.fi if self.fi is not None else self.ai
        if accepted is not None:
            # pyFAI Geometry.promote/deepcopy does not copy _parallax.
            # Use the checked project promotion so each worker preserves
            # the accepted detector config, sensor, wavelength, and exact
            # enabled/disabled parallax state.
            from xrd_tools.integrate.gid import _fiber_from_integrator
            return _fiber_from_integrator(
                accepted,
                incident_angle=float(self.initial_incident_angle or 0.0),
                tilt_angle=float(gi.tilt_angle),
                sample_orientation=int(gi.sample_orientation),
            )
        return poni_to_fiber_integrator(
            self.scan.poni,
            incident_angle=float(self.initial_incident_angle or 0.0),
            tilt_angle=float(gi.tilt_angle),
            sample_orientation=int(gi.sample_orientation),
        )


def _planned_workers(executor: Any | None) -> int:
    """The worker count of the pool a session that owns it will build (``_coerce_executor``, streaming default)."""
    if isinstance(executor, int) and not isinstance(executor, bool):
        return max(1, executor)
    from xrd_tools.core import reduction_worker_cap
    return reduction_worker_cap()


def _owns_its_pool(executor: Any | None, execution: str) -> bool:
    """Whether a session with this ``executor`` builds (and so shuts down and joins) its own worker pool: a worker
    count or True, or none at all for streaming, which then builds a default one."""
    if executor is True or (isinstance(executor, int) and not isinstance(executor, bool)):
        return True
    return executor in (None, False) and execution == "streaming"


def _coerce_executor(executor: Any | None):
    if executor is None or executor is False:
        return None, False
    if executor is True:
        # MEM-3: cap the "just give me a pool" default at the RAM-aware knee.
        from xrd_tools.core import reduction_worker_cap
        return ThreadPoolExecutor(max_workers=reduction_worker_cap()), True
    if isinstance(executor, int):
        if executor <= 0:
            raise ValueError(f"executor worker count must be > 0; got {executor}")
        return ThreadPoolExecutor(max_workers=executor), True
    if hasattr(executor, "submit"):
        return executor, False
    raise TypeError(
        "executor must be None, False, True, a positive worker count, "
        "or an object with submit()"
    )


class _ReductionCancelled(Exception):
    """Internal sentinel used to stop queued worker tasks without failure."""


# How often a parked worker or writer wakes to re-check its item's decision.
# The orchestrating caller publishes microseconds later on EVERY path, failure
# transactions included, and an expired wake is never an outcome (§19.4).
_TICKET_DECISION_TIMEOUT = 60.0
_TICKET_ACCEPTED, _TICKET_REJECTED = "ACCEPTED", "REJECTED"
_MISSING = object()


def _require_positive_exact_int(value: Any, name: str) -> None:
    if type(value) is not int or value < 1:
        raise TypeError(f"{name} must be a positive exact int; got {value!r}")


class _InFlightWindow:
    __slots__ = ("limit", "_members", "_changed")

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._members: dict[_StreamPublication, None] = {}
        self._changed = threading.Event()

    def try_acquire(self, ticket: _StreamPublication, timeout: float) -> bool:
        if ticket in self._members:
            return True
        if len(self._members) < self.limit:
            self._members[ticket] = None
            return True
        self._changed.wait(timeout)
        self._changed.clear()
        return False

    def idle(self) -> bool:
        """No frame in flight (read by the one orchestrating thread before it submits)."""
        return not self._members

    def release(self, ticket: _StreamPublication) -> bool:
        first: BaseException | None = None
        try:
            removed = self._members.pop(ticket, _MISSING) is not _MISSING
        except BaseException as exc:
            first = exc
            try:
                removed = self._members.pop(ticket, _MISSING) is not _MISSING
            except BaseException:
                raise first
        if removed or first is not None:
            try:
                self._changed.set()
            except BaseException as exc:
                first = first or exc
                try:
                    self._changed.set()
                except BaseException:
                    raise first
        if first is not None:
            raise first
        return removed


class _StreamPublication:
    __slots__ = ("frame", "future", "unstage", "_decision", "_decided")

    def __init__(self, frame: Frame) -> None:
        self.frame = frame
        self.future: Any = None
        self.unstage: Callable[[], None] | None = None
        self._decision: tuple[str, int | None] | None = None
        self._decided = threading.Event()

    @property
    def decision(self) -> tuple[str, int | None] | None:
        return self._decision

    def store_accepted(self, attempt: int | None) -> None:
        if attempt is not None:
            _require_positive_exact_int(attempt, "published attempt")
        receipt = (_TICKET_ACCEPTED, attempt)
        current = self._decision
        if current is None:
            self._decision = receipt
        elif current != receipt:
            raise RuntimeError("contradictory publication decision")

    def reject_and_wake(self) -> None:
        current = self._decision
        if current is None:
            self._decision = (_TICKET_REJECTED, None)
        elif current[0] != _TICKET_REJECTED:
            raise RuntimeError("accepted publication cannot be rejected")
        self._decided.set()

    def complete_wake(self) -> None:
        if self._decision is None:
            raise RuntimeError("cannot wake an undecided publication")
        self._decided.set()

    def take_rejection_undo(self) -> Callable[[], None] | None:
        receipt = self._decision
        if receipt is not None and receipt[0] == _TICKET_ACCEPTED:
            return None
        undo = self.unstage
        self.unstage = None
        return undo

    def await_decision(self, timeout: float = _TICKET_DECISION_TIMEOUT
                       ) -> tuple[str, int | None]:
        while True:
            self._decided.wait(timeout)
            receipt = self._decision
            if receipt is not None:
                return receipt


# Pushed onto a streaming session's write queue by ``finish`` to tell the
# single writer/consumer thread to drain and exit.
_STREAM_SENTINEL = object()


def _cancel_pending_futures(pending: list[tuple[Frame, Any]], *, worker: Any | None) -> None:
    if worker is None:
        return
    for _frame, candidate in pending:
        cancel = getattr(candidate, "cancel", None)
        if callable(cancel):
            cancel()


def _wait_pending_futures(pending: list[tuple[Frame, Any]], *, worker: Any | None) -> None:
    """Block until every pending future has resolved (done or cancelled).

    Error-path companion to :func:`_cancel_pending_futures` (D6): callers
    that are about to release the pending frames' image refs must first wait
    out the already-running tail, or a still-running ``_reduce_frame``
    re-pins ``frame.image`` after the clear.  Exceptions/cancellations are
    swallowed here -- the caller is re-raising the original error.
    """
    if worker is None:
        return
    for _frame, candidate in pending:
        result = getattr(candidate, "result", None)
        if not callable(result):
            continue
        try:
            result()
        except BaseException:
            pass


#: Env-gated diagnostic: log which 1-D producer ran and whether it returned sigma.
_DEBUG_UNCERTAINTY = os.environ.get("XDART_DEBUG_UNCERTAINTY") == "1"
_FLOAT32_CSR_ERROR_MODELS = frozenset((None, "no", "poisson", "azimuthal", "hybrid"))
_FLOAT32_CSR_EXTRAS = frozenset(("correctSolidAngle", "dummy", "delta_dummy", "safe"))


def _float32_csr_options_are_safe(
    integration: Integration1DPlan | Integration2DPlan,
) -> bool:
    if type(integration.method) is not str or integration.method != "csr":
        return False
    error_model = integration.error_model
    if (
        error_model is not None
        and (
            type(error_model) is not str
            or error_model not in _FLOAT32_CSR_ERROR_MODELS
        )
    ):
        return False
    extra = integration.extra
    if type(extra) is not dict or not set(extra).issubset(_FLOAT32_CSR_EXTRAS):
        return False
    if any(type(extra[key]) is not bool for key in ("correctSolidAngle", "safe") if key in extra):
        return False
    for key in ("dummy", "delta_dummy"):
        value = extra.get(key)
        if value is None:
            continue
        if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
            return False
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return False
        if (not np.isfinite(number)
                or abs(number) > np.finfo(np.float32).max
                or float(np.float32(number)) != number):
            return False
    return True


def _stock_pyfai_float32_input_semantics(ai: Any) -> bool:
    if (
        type(ai).__module__ != "pyFAI.integrator.azimuthal"
        or type(ai).__name__ != "AzimuthalIntegrator"
    ):
        return False
    try:
        from pyFAI.detectors import Detector
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError: return False

    detector = getattr(ai, "detector", None)
    return (
        type(ai) is AzimuthalIntegrator
        and detector is not None
        and getattr(type(detector), "get_dummies", None) is Detector.get_dummies
        and not any(name in getattr(ai, "__dict__", {})
                    for name in ("integrate1d", "integrate2d"))
        and "get_dummies" not in getattr(detector, "__dict__", {})
    )


def _stock_pyfai_detector_mask_semantics(
    ai: Any,
    image_shape: tuple[int, int] | None = None,
) -> bool:
    """Whether ``mask=None`` is the exact stock cached-detector-mask path."""
    try:
        from pyFAI.detectors import Detector
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError:
        return False
    detector = getattr(ai, "detector", None)
    admitted = (
        type(ai) is AzimuthalIntegrator
        and detector is not None
        and not any(
            name in getattr(ai, "__dict__", {})
            for name in ("integrate1d", "integrate2d")
        )
        and getattr(type(detector), "mask", None) is Detector.mask
        and getattr(type(detector), "get_mask_crc", None) is Detector.get_mask_crc
        and callable(getattr(ai, "reset_engines", None))
    )
    if not admitted or image_shape is None:
        return admitted
    try:
        detector_shape = getattr(detector, "shape", None)
        detector_mask = detector.mask
    except MemoryError:
        raise
    except Exception:
        return False
    if detector_shape is None or tuple(detector_shape) != tuple(image_shape):
        return False
    return (
        detector_mask is None
        or np.asarray(detector_mask).shape == tuple(image_shape)
    )


def _can_use_owned_float32_csr(
    raw_image: np.ndarray,
    background: np.ndarray | float | None,
    plan: ReductionPlan,
    *,
    integrator_input_safe: bool,
) -> bool:
    enabled = tuple(item for item in (
        plan.integration_1d, plan.integration_2d) if item is not None)
    return (
        raw_image.ndim == 2
        and raw_image.dtype.type in (np.uint8, np.uint16, np.uint32)
        and raw_image.dtype.isnative
        and raw_image.flags.c_contiguous
        and plan.gi is None
        and background is None
        and plan.flat is None
        and plan.dark is None
        and integrator_input_safe is True
        and bool(enabled)
        and not (
            plan.integration_1d is not None
            and str(plan.integration_1d.unit or "").lower() == "chi_deg"
        )
        and all(_float32_csr_options_are_safe(item) for item in enabled)
    )


def standard_chi_profile(plan: ReductionPlan) -> bool:
    """Whether the 1-D output is the standard (non-GI) χ profile.

    pyFAI integrates that profile without variance, so it carries no sigma
    even when an error model is set.
    """
    p1 = plan.integration_1d
    return plan.gi is None and p1 is not None and str(p1.unit or "").lower() == "chi_deg"


def result_1d_has_sigma(plan: ReductionPlan) -> bool:
    """Whether the 1-D result carries sigma.

    Uncertainty is requested by an error model other than ``"no"`` or by an
    explicit ``variance``. Only pyFAI's radial integration propagates it: the
    standard q/2θ profile and the grazing-incidence total-q profile over the full
    χ range. The χ profile, a total-q χ wedge (``integrate1d_polar``) and the
    other grazing-incidence profiles return none, as does a refracted total-q
    profile (the fiber path, GI-CORRECTIONS-1222). The dispatch uses the same
    predicates, and a test pins this rule to every producer's actual output.
    """
    p1 = plan.integration_1d
    if p1 is None:
        return False
    model = p1.error_model
    if (model is None or str(model).strip().lower() == "no") and "variance" not in p1.extra:
        return False
    if plan.gi is None:
        return not standard_chi_profile(plan)
    from xrd_tools.integrate.gid import gi_total_q_uses_radial

    refracted = plan.gi_corrections is not None and bool(plan.gi_corrections.refraction)
    return plan.gi.mode_1d is GI1DMode.Q_TOTAL and gi_total_q_uses_radial(p1.azimuth_range) and not refracted


def _reduce_frame(
    frame: Frame,
    raw_image: np.ndarray | None,
    plan: ReductionPlan,
    integrators: _ReductionIntegratorProvider,
    plan_masks: dict[tuple[int, int], np.ndarray | None],
    frame_masks: dict[tuple[int, tuple[int, int]], tuple[Any, np.ndarray | None]] | None = None,
    cancel_token: CancelToken | None = None,
    warned_monitor_keys: set[str] | None = None,
    *,
    include_corrected_image: bool = False,
    include_worker_thumbnail_prep: bool = False,
    strict: StrictPolicy | None = None,
    plan_derived: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> FrameReduction:
    if _cancel_requested(cancel_token):
        raise _ReductionCancelled
    point_policy = (frame.metadata or {}).get("point_images")
    grouped = isinstance(point_policy, Mapping)
    signed_point = _signed_point_difference(frame.metadata)
    if signed_point and grouped:
        frame.metadata = {**frame.metadata, "point_images": {
            **point_policy, "positive_total_screening": False,
        }}
    if grouped and frame.point_statistics_loader is not None:
        statistics = frame.point_statistics_loader(
            frame.index,
            poisson=_wants_poisson(plan),
            native_transform=lambda native: _condition_point_operand(native, plan),
        )
        raw_image = statistics.signal
        frame.point_variance = statistics.variance
        frame.point_exposure_multiplier = statistics.exposure_multiplier
    if grouped and float(frame.point_exposure_multiplier) == 0.0:
        if frame.background is not None:
            raise ValueError("Difference does not support an external frame background")
        plan = replace(plan, dark=None)
    if raw_image is not None:
        frame.image = np.asarray(raw_image)
    raw_image_arr = np.asarray(frame.load_image())  # pre-float: integer dtype for the saturation ceiling
    use_float32_csr = not grouped and _can_use_owned_float32_csr(
        raw_image_arr,
        frame.background,
        plan,
        integrator_input_safe=_stock_pyfai_float32_input_semantics(
            getattr(integrators, "ai", None),
        ),
    )
    image = (
        np.array(raw_image_arr, dtype=np.float32, order="C", copy=True)
        if use_float32_csr
        else raw_image_arr.astype(float)
    )
    if _cancel_requested(cancel_token):
        raise _ReductionCancelled
    if image.ndim != 2:
        raise ValueError(f"Frame {frame.index} image must be 2D; got shape {image.shape}")
    _validate_frame_inputs(frame, image.shape, frame_masks)
    background = _dark_corrected_background(frame, plan)
    corrected_image = (
        _thumbnail_corrected_image(raw_image_arr, background, plan.flat, plan.dark)
        if include_corrected_image
        else None
    )
    # Compare native values: uint32 neighbours above 2**24 can collapse when
    # converted to float32. Explicit bounds already suppress saturation in the
    # plan, and both policies reject into the same owned integration buffer.
    value_mask = _threshold_mask(raw_image_arr, plan) if use_float32_csr else None
    if value_mask is None and not grouped:
        value_mask = detector_value_mask(
            None, raw_image_arr, enabled=bool(plan.mask_saturation),
            saturation=plan.saturation,
        )
    if value_mask is not None:
        # Like intensity thresholds, reject values in the owned working image.
        # Keep the native dtype for detection and the static geometric mask for
        # integration axes/cache reuse; a recovered pixel is valid next frame.
        image[value_mask] = np.nan
    variance = None
    if not use_float32_csr:
        if not grouped:
            image = _apply_thresholds_owned(image, plan)
        variance = _poisson_variance(image, frame, plan, plan_derived)
        image = _subtract_background(image, background)
    # Poisson plans with a dark or background integrate with an explicit variance.
    grid = (plan.extra or {}).get(ENERGY_SCAN_Q_RANGES)
    p1_frame = _with_variance(_on_energy_scan_grid(plan.integration_1d, grid, "1d"), variance)
    p2_frame = _with_variance(_on_energy_scan_grid(plan.integration_2d, grid, "2d"), variance)
    plan_mask = _cached_mask_for_shape(
        plan.mask,
        image.shape,
        "ReductionPlan.mask",
        plan_masks,
    )
    frame_mask = _combined_mask(None, frame.mask, image.shape, frame_masks)
    extra_results_2d: dict[str, IntegrationResult2D] | None = None
    gi_record: dict[str, Any] | None = None  # GI-CORRECTIONS-1222: the frame's correction facts
    support_capture = getattr(integrators, "support", None)
    angular_support_1d = None

    if plan.gi is not None:
        mask = (
            frame_mask
            if plan_mask is None
            else plan_mask
            if frame_mask is None
            else plan_mask | frame_mask
        )
        # the frame's own angle first: with the Run's store, each angle keeps its own integrator
        incident_angle = _resolve_gi_incident_angle(frame, plan.gi)
        fi = integrators.fiber(incident_angle, plan_mask, image.shape, static_mask=frame_mask is None)
        at_energy = getattr(integrators, "at_frame_energy", None)
        if at_energy is not None:
            at_energy(fi, frame, image.shape, warm=False)
        # GI-CORRECTIONS-1222: the frame's correction terms, once per frame geometry (None: no correction science)
        gi_spec = plan.gi_corrections
        gi_terms = (None if gi_spec is None
                    else _frame_gi_terms(integrators, gi_spec, fi, incident_angle, plan.gi, image.shape,
                                         energy_eV=_frame_admitted_energy_eV(integrators, plan, frame.index)))
        gi_flat = plan.flat
        if gi_terms is not None and gi_spec.optical:
            gi_flat, faults = _frame_gi_composed_flat(integrators, gi_terms, plan.flat)
            _validate_gi_weight_faults(faults, gi_terms.horizon, fi, mask, image, plan.dark)
        gi_applied: dict[str, dict] = {}
        origins = (plan.extra or {}).get(GI_RANGE_ORIGINS) or {}
        mask_1d, footprint_1d, gi_applied["1d"] = _gi_dispatch(gi_terms, gi_spec, mask, mode=plan.gi.mode_1d)
        if gi_applied["1d"]:
            gi_applied["1d"]["range_origin"] = dict(origins.get("1d") or {})
        r1d = (
            _run_gi_1d(
                image,
                fi,
                p1_frame,
                plan.gi,
                mask=mask_1d,
                incident_angle=incident_angle,
                normalization_factor=_normalization_for(
                    frame, plan.integration_1d, warned_monitor_keys, strict=strict),
                flat=gi_flat,
                dark=plan.dark,
                footprint_factor=footprint_1d,
                refraction=_gi_refraction(gi_terms, gi_spec, plan.gi.mode_1d),
            )
            if plan.integration_1d is not None else None
        )
        if support_capture is not None and r1d is not None:
            angular_support_1d = _gi_frame_support(
                support_capture, fi, mask_1d, plan, p1_frame, incident_angle, r1d, grouped, cancel_token)
        mask_2d, footprint_2d, gi_applied["2d"] = _gi_dispatch(gi_terms, gi_spec, mask, mode=plan.gi.mode_2d)
        if gi_applied["2d"]:
            gi_applied["2d"]["range_origin"] = dict(origins.get("2d") or {})
        r2d = (
            _run_gi_2d(
                image,
                fi,
                p2_frame,
                plan.gi,
                mask=mask_2d,
                incident_angle=incident_angle,
                normalization_factor=_normalization_for(
                    frame, plan.integration_2d, warned_monitor_keys, strict=strict),
                flat=gi_flat,
                dark=plan.dark,
                footprint_factor=footprint_2d,
                refraction=_gi_refraction(gi_terms, gi_spec, plan.gi.mode_2d),
            )
            if plan.integration_2d is not None else None
        )
        for companion in companion_modes_2d(plan):
            single = _companion_plan(plan, companion)
            if extra_results_2d is None:
                extra_results_2d = {}
            mask_c, footprint_c, gi_applied[f"2d:{companion}"] = _gi_dispatch(
                gi_terms, gi_spec, mask, mode=single.gi.mode_2d)
            if gi_applied[f"2d:{companion}"]:
                gi_applied[f"2d:{companion}"]["range_origin"] = dict(origins.get(f"2d:{companion}") or {})
            extra_results_2d[companion] = _run_gi_2d(
                image,
                fi,
                single.integration_2d,
                single.gi,
                mask=mask_c,
                incident_angle=incident_angle,
                normalization_factor=_normalization_for(
                    frame, single.integration_2d, warned_monitor_keys, strict=strict),
                flat=gi_flat,
                dark=plan.dark,
                footprint_factor=footprint_c,
                refraction=_gi_refraction(gi_terms, gi_spec, single.gi.mode_2d),
            )
        if gi_terms is not None:
            produced = {"1d": r1d is not None, "2d": r2d is not None}
            gi_record = {**gi_terms.record(), "outputs": {
                key: value for key, value in gi_applied.items() if produced.get(key, True)}}
            if gi_spec.specular_check:  # C1a: advisory, on the accepted raw image; no reduction array or mask changes
                gi_record["specular"] = _gi_specular(raw_image_arr, fi, plan, mask, incident_angle).record()
        done = getattr(integrators, "fiber_done", None)
        if done is not None:
            done()  # every GI integration of this frame succeeded: its integrator may go back to the store
    else:
        p1 = p1_frame
        chi_mode = standard_chi_profile(plan)
        unsafe_dynamic_mask_cache = any(
            item is not None
            and "safe" in item.extra
            and item.extra["safe"] is not True
            for item in (p1, plan.integration_2d)
        )
        ai = None
        mask = None
        integration_mask = None
        detector_mask_is_bound = False
        has_run_constant_mask = False
        if (frame_mask is None and not chi_mode
                and not unsafe_dynamic_mask_cache):
            # Only the static plan mask may be bound into an integrator cache.
            # Value-based exclusions belong to the current native frame.
            mask = plan_mask
            has_run_constant_mask = True
            binder = getattr(integrators, "standard_with_run_mask", None)
            if has_run_constant_mask and callable(binder):
                ai, bound = binder(mask, image.shape)
                if bound:
                    integration_mask = None
                    detector_mask_is_bound = True
                else:
                    integration_mask = mask
        if not has_run_constant_mask:
            mask = (
                frame_mask
                if plan_mask is None
                else plan_mask
                if frame_mask is None
                else plan_mask | frame_mask
            )
            integration_mask = mask
        elif ai is None:
            integration_mask = mask
        if ai is None:
            ai = integrators.standard()
        at_energy = getattr(integrators, "at_frame_energy", None)
        if at_energy is not None:
            at_energy(ai, frame, image.shape, warm=True)
        # Each dimension takes its own native chi-window call (_native_azimuth_window).
        ai_1d, range_1d, turn_1d = (
            (ai, None, 0.0) if p1 is None else _windowed_integrator(
                integrators, ai, frame, image.shape, p1, radial=not chi_mode))
        if chi_mode:
            # Non-GI azimuthal profile (Mode A): the output axis is chi, while
            # radial_range is the q band to integrate over.  Mirror
            # xdart.LiveFrame.integrate_1d's legacy dispatch to
            # integrate_radial; pyFAI's normal integrate1d would interpret the
            # q band as a chi output range and persist a garbage sliver.
            chi_extra = dict(p1.extra)
            chi_extra.pop("error_model", None)
            chi_extra.pop("variance", None)
            # S-4 (input half): shift an explicit chi range by -azimuth_offset into
            # the raw pyFAI frame BEFORE integrating -- the exact mirror of the 2D
            # (_integration_azimuth_range) -- so an explicit panel-frame range read
            # off the offset-labeled axes integrates the SAME bins as the 2D.  The
            # output axis is relabeled +offset below.  (Raw range passed straight
            # through would integrate 90deg off the 2D for the default offset.)
            if range_1d is not None:
                chi_extra.setdefault("azimuth_range", range_1d)
            r1d = integrate_radial(
                image,
                ai_1d,
                npt=p1.npt,
                npt_rad=p1.npt_rad,
                radial_unit="q_A^-1",
                method=p1.method,
                mask=integration_mask,
                radial_range=p1.radial_range,
                polarization_factor=p1.polarization_factor,
                normalization_factor=_normalization_for(
                    frame, p1, warned_monitor_keys, strict=strict),
                **_detector_kwargs(plan),
                **chi_extra,
            )
        else:
            r1d = (
                integrate_1d(
                    image,
                    ai_1d,
                    npt=p1.npt,
                    unit=p1.unit,
                    method=p1.method,
                    mask=integration_mask,
                    radial_range=p1.radial_range,
                    azimuth_range=range_1d,
                    error_model=p1.error_model,
                    polarization_factor=p1.polarization_factor,
                    normalization_factor=_normalization_for(
                        frame, p1, warned_monitor_keys, strict=strict),
                    _detector_mask_is_bound=detector_mask_is_bound,
                    **_detector_kwargs(plan),
                    **p1.extra,
                )
                if p1 is not None else None
            )
        if support_capture is not None and r1d is not None and p1 is not None:
            angular_support_1d = _standard_frame_support(
                support_capture, ai_1d, integration_mask, detector_mask_is_bound, p1, r1d, chi_mode, grouped,
                cancel_token)
        # S-4: re-add chi_offset to the 1D chi OUTPUT axis (mirror the 2D
        # r2d.azimuthal += azimuth_offset below), so the written Mode-A (chi_deg)
        # chi axis matches the 2D cake chi instead of staying in the raw pyFAI
        # frame 90deg out.  Standard mode only (GI keeps azimuth_offset 0).
        # A window moved by a whole turn returns to the panel interval too.
        shift_1d = float(getattr(p1, "azimuth_offset", 0.0) or 0.0) - turn_1d
        if (r1d is not None and p1 is not None
                and str(getattr(p1, "unit", "") or "").lower() == "chi_deg"
                and shift_1d):
            r1d.radial = np.asarray(r1d.radial, dtype=float) + shift_1d
        ai_2d, range_2d, turn_2d = (
            (ai, None, 0.0) if plan.integration_2d is None else _windowed_integrator(
                integrators, ai, frame, image.shape, p2_frame, radial=False))
        r2d = (
            integrate_2d(
                image,
                ai_2d,
                npt_rad=p2_frame.npt_rad,
                npt_azim=p2_frame.npt_azim,
                unit=p2_frame.unit,
                method=p2_frame.method,
                mask=integration_mask,
                radial_range=p2_frame.radial_range,
                azimuth_range=range_2d,
                error_model=p2_frame.error_model,
                polarization_factor=p2_frame.polarization_factor,
                normalization_factor=_normalization_for(
                    frame, p2_frame, warned_monitor_keys, strict=strict),
                _detector_mask_is_bound=detector_mask_is_bound,
                **_detector_kwargs(plan),
                **p2_frame.extra,
            )
            if plan.integration_2d is not None else None
        )
        if r2d is not None:
            shift_2d = float(plan.integration_2d.azimuth_offset or 0.0) - turn_2d
            if shift_2d:
                r2d.azimuthal = r2d.azimuthal + shift_2d

    if _DEBUG_UNCERTAINTY and r1d is not None:
        p1 = plan.integration_1d
        logger.info("xdart-uncertainty %s", {
            "frame": frame.index,
            "gi_mode": None if plan.gi is None else plan.gi.mode_1d.value,
            "gi_method": None if plan.gi is None else plan.gi.method,
            "unit": str(p1.unit), "method": p1.method,
            "azimuth_range": p1.azimuth_range is not None,
            "error_model": p1.error_model, "variance": "variance" in p1.extra,
            "sigma": r1d.sigma is not None,
        })

    # D7 loud: a 2D integration with no usable data (all-dummy) would persist
    # nothing meaningful.  Under a loud policy RAISE (the streaming writer
    # records the failure + skips the frame, then re-raises at finish() — never
    # writing bad data); under graceful the all-dummy result is returned and
    # dropped per-frame downstream (the publication gate / writer), never
    # aborting a whole-scan save.
    if (strict is not None and strict.gi_all_dummy
            and r2d is not None and (_is_all_dummy_2d(r2d, signed=signed_point)
                                    or signed_point and not np.isfinite(image).any())):
        raise GIAllDummyError(
            f"frame {frame.index}: the 2D integration is entirely dummy "
            "(no usable data); pass StrictPolicy.graceful() to drop it "
            "per-frame instead of raising."
        )
    mode_1d, mode_2d = _plan_mode_keys(plan)
    reduction = FrameReduction(
        frame_index=frame.index,
        result_1d=r1d,
        result_2d=r2d,
        mode_1d=mode_1d,
        mode_2d=mode_2d,
        extra_results_2d=extra_results_2d,
        metadata=dict(frame.metadata),
        corrected_image=corrected_image,
        angular_support_1d=angular_support_1d,
        gi_corrections=gi_record,
    )
    if include_worker_thumbnail_prep:
        # Every execution backend must carry native threshold membership to
        # the persisted preview. GI/non-CSR integrate a separate float64
        # buffer; their corrected raw thumbnail has not received those NaNs.
        # Grouped points were conditioned per operand, before composition.
        thumbnail_values = (value_mask if value_mask is not None or grouped
                            else _threshold_mask(raw_image_arr, plan))
        thumbnail_mask = (
            mask if thumbnail_values is None
            else thumbnail_values if mask is None
            else mask | thumbnail_values
        )
        reduction._worker_thumbnail_prep = _WorkerThumbnailPrep(thumbnail_mask, background, plan)
    return reduction


def _support_capture(policy: Any):
    """The Run's capture owner for ``policy`` (None: the default policy), or None when nothing is captured.

    ``False`` names a path that never captures support (Average): no profile and nothing saved.
    """
    from xrd_tools.analysis.angular_support import AngularSupportPolicy, RunSupportCapture
    if policy is False:
        return None
    policy = AngularSupportPolicy() if policy is None else policy
    if type(policy) is not AngularSupportPolicy:
        raise TypeError("angular_support must be an AngularSupportPolicy or None")
    return RunSupportCapture(policy)  # off (decision 6): its frames carry recording_disabled, nothing computed


def _support_unavailable(reason: Any, unit: str, detail: str = "") -> Any:
    from xrd_tools.core.angular_support import AngularSupportProfile, SupportOrigin
    return AngularSupportProfile.unavailable(reason, origin=SupportOrigin.RUN, radial_unit=unit, detail=detail)


def _guarded_support(build: Callable[[], Any], unit: str) -> Any:
    """Support never fails a frame: an unexpected kernel error is logged and named, intensity unaffected.
    The Run's own cancellation, observed inside the kernel, stops the frame as any cancellation does."""
    from xrd_tools.analysis.angular_support import SupportCancelled
    from xrd_tools.core.angular_support import SupportReason
    try:
        return build()
    except (_ReductionCancelled, SupportCancelled):
        raise _ReductionCancelled from None
    except Exception as error:  # noqa: BLE001 - support is derived, never a reason to lose a frame
        logger.exception("angular support capture failed")
        return _support_unavailable(SupportReason.UNQUALIFIED_GEOMETRY, unit,
                                    f"support capture failed: {type(error).__name__}")


def _standard_frame_support(capture: Any, ai: Any, explicit: np.ndarray | None, bound: bool,
                            p1: Integration1DPlan, r1d: IntegrationResult1D, chi_mode: bool, grouped: bool,
                            cancel_token: CancelToken | None = None) -> Any:
    """Support of an Int Standard native radial profile, from the mask and window the reducer applied."""
    from xrd_tools.analysis.angular_support import admitted_window
    from xrd_tools.core.angular_support import SupportReason
    unit = str(getattr(r1d, "unit", "") or getattr(p1, "unit", "") or "")
    if grouped:  # Average never captures support; its outputs name it from their kind
        return None
    if chi_mode:
        return _support_unavailable(SupportReason.NOT_RADIAL_PROFILE, unit)
    if not capture.policy.enabled:  # “Record angular coverage” off: no mask or kernel work at all
        return _support_unavailable(SupportReason.RECORDING_DISABLED, unit)

    def build():
        mask, digest = capture.applied_mask(ai, explicit, bound=bound)
        window = admitted_window(p1.azimuth_range, reducer="int_standard",
                                 offset_deg=float(p1.azimuth_offset or 0.0),
                                 chi_disc_at_pi=bool(getattr(ai, "chiDiscAtPi", True)))
        return capture.profile(integrator=ai, mask=mask, mask_digest=digest, convention="detector_chi",
                               radial_unit=unit, centres=r1d.radial, wavelength_m=getattr(ai, "wavelength", None),
                               window=window, radial_range=p1.radial_range,
                               cancel=lambda: _cancel_requested(cancel_token))
    return _guarded_support(build, unit)


def _gi_frame_support(capture: Any, fi: Any, explicit: np.ndarray | None, plan: ReductionPlan,
                      p1: Integration1DPlan, incident_angle: float, r1d: IntegrationResult1D, grouped: bool,
                      cancel_token: CancelToken | None = None) -> Any:
    """Support of Int's GI total-q profile in χ_GI (its fast path admits the full turn, its polar path a window)."""
    from xrd_tools.analysis.angular_support import admitted_window
    from xrd_tools.core.angular_support import SupportReason
    gi = plan.gi
    unit = "q_A^-1" if "A^-1" in str(getattr(p1, "unit", "") or "") else "q_nm^-1"
    if grouped:  # Average never captures support; its outputs name it from their kind
        return None
    if gi.mode_1d is not GI1DMode.Q_TOTAL:
        return _support_unavailable(SupportReason.NOT_RADIAL_PROFILE, str(getattr(r1d, "unit", "") or unit))
    if plan.gi_corrections is not None and plan.gi_corrections.refraction:
        # GI-CORRECTIONS-1222: the support owner computes coverage on the measured projection only
        return _support_unavailable(SupportReason.REFRACTED_PROJECTION, unit)
    if not capture.policy.enabled:  # “Record angular coverage” off: no mask or kernel work at all
        return _support_unavailable(SupportReason.RECORDING_DISABLED, unit)

    def build():
        mask, digest = capture.applied_mask(fi, explicit, bound=False)
        window = admitted_window(p1.azimuth_range, reducer="int_gi_total_q")
        angles = (float(incident_angle), float(gi.tilt_angle), int(gi.sample_orientation))
        return capture.profile(integrator=fi, mask=mask, mask_digest=digest, convention="gi_chi",
                               radial_unit=unit, centres=r1d.radial, wavelength_m=getattr(fi, "wavelength", None),
                               window=window, gi=angles, radial_range=p1.radial_range,
                               cancel=lambda: _cancel_requested(cancel_token))
    return _guarded_support(build, unit)


def _wants_poisson(plan: ReductionPlan) -> bool:
    return any(item is not None and item.error_model == "poisson" and "variance" not in item.extra
               for item in (plan.integration_1d, plan.integration_2d))


def _condition_point_operand(native, plan: ReductionPlan):
    native = np.asarray(native)
    image = native.astype(float)
    invalid = detector_value_mask(None, native, enabled=bool(plan.mask_saturation), saturation=plan.saturation)
    if invalid is not None:
        image[invalid] = np.nan
    if plan.flat is not None:
        flat = np.asarray(plan.flat)
        if flat.shape != native.shape:
            raise ValueError("flat field shape must match each native detector operand")
        image[~np.isfinite(flat) | (flat <= 0)] = np.nan
    return _apply_thresholds_owned(image, plan)


def _poisson_variance(image, frame, plan: ReductionPlan, derived=None) -> np.ndarray | None:
    """Poisson variance of raw − dark − background, for plans that ask for Poisson sigma.

    pyFAI's Poisson model sees only the image it integrates and treats a dark as
    noiseless. The variance of the difference is pyFAI's max(1, raw), plus the
    dark's counts (the counting noise of a single-exposure dark; one averaged from
    many exposures is overstated), plus the background's own (its variance factor
    times the background). A dark-corrected background (see
    ``_dark_corrected_background``) returns part of the dark, so the dark's
    counts are weighted by (1 − scale)². A NaN dark pixel gives NaN, a pixel pyFAI
    masks. The dark's counts are clipped at 0 once a session (``_clipped_dark``).
    """
    factor = getattr(frame, "background_variance_factor", None)
    background = None if factor is None else frame.background
    point_variance = getattr(frame, "point_variance", None)
    if (background is None and plan.dark is None and point_variance is None) or not _wants_poisson(plan):
        return None
    variance = np.maximum(image, 1.0) if point_variance is None else np.array(point_variance, dtype=float, copy=True)
    if plan.dark is not None:
        # raw − dark − scale·(background − dark) holds the dark with weight 1 − scale.
        scale = (None if frame.background is None
                 else getattr(frame, "background_scale", None))
        multiplier = float(getattr(frame, "point_exposure_multiplier", 1.0))
        weight = (multiplier - (0.0 if scale is None else float(scale))) ** 2
        if weight == 1.0:
            variance += _clipped_dark(plan, derived)
        elif weight:
            variance += weight * _clipped_dark(plan, derived)
    if background is not None:
        variance += np.clip(np.asarray(factor) * np.asarray(background, dtype=float), 0.0, None)
    return variance


def _clipped_dark(plan: ReductionPlan, derived) -> np.ndarray:
    """The plan's dark clipped at 0 counts (a negative dark adds no variance), once a session (AUD-7): kept
    in the session's ``derived`` arrays, which its workers share as they share its mask cache (a concurrent
    first use computes the same array), for the dark it was clipped from. Without ``derived`` (a direct
    ``_reduce_frame`` call), clipped each time."""
    if derived is None:
        return np.clip(plan.dark, 0.0, None)
    held = derived.get("dark_clipped")
    if held is None or held[0] is not plan.dark:
        clipped = np.clip(plan.dark, 0.0, None)
        clipped.setflags(write=False)
        held = derived["dark_clipped"] = (plan.dark, clipped)
    return held[1]


def _dark_corrected_background(frame, plan: ReductionPlan):
    """The background as subtracted from the frame.

    A background image taken with the same detector holds the dark too, and pyFAI
    already subtracts the dark from the frame; so with a dark the frame loses
    scale · (background − dark), where scale is the factor the background image
    was multiplied by. A background without a recorded scale is taken as it is.
    """
    background = frame.background
    scale = getattr(frame, "background_scale", None)
    if background is None or plan.dark is None or scale is None:
        return background
    return np.asarray(background, dtype=float) - float(scale) * np.asarray(plan.dark, dtype=float)


def _with_variance(item, variance):
    """The integration with an explicit variance in place of its Poisson model."""
    if variance is None or item is None or item.error_model != "poisson" or "variance" in item.extra:
        return item
    return replace(item, error_model=None, extra={**item.extra, "variance": variance})


def _detector_kwargs(plan: ReductionPlan) -> dict[str, Any]:
    """pyFAI's ``flat`` and ``dark`` keywords for those the plan carries."""
    return {name: value for name, value in (("flat", plan.flat), ("dark", plan.dark))
            if value is not None}


def _thumbnail_corrected_image(
    raw_image: np.ndarray,
    background: np.ndarray | float | None,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
) -> np.ndarray:
    """Return a float32 raw − dark − background image, flat-corrected, for thumbnails."""
    raw = np.asarray(raw_image)
    corrected = np.array(raw, dtype=np.float32, copy=True)
    if dark is not None:
        np.subtract(corrected, np.asarray(dark, dtype=np.float32), out=corrected)
    bg = None if background is None else np.asarray(background, dtype=np.float32)
    if bg is not None and not (bg.ndim == 0 and float(bg) == 0.0):
        np.subtract(corrected, bg, out=corrected)
    if flat is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(corrected, np.asarray(flat, dtype=np.float32), out=corrected)
    return corrected


def _apply_thresholds(image: np.ndarray, plan: ReductionPlan) -> np.ndarray:
    if plan.threshold_min is None and plan.threshold_max is None:
        return image
    out = np.array(image, dtype=float, copy=True)
    return _apply_threshold_bounds_in_place(out, plan)


def _apply_thresholds_owned(
    image: np.ndarray,
    plan: ReductionPlan,
) -> np.ndarray:
    """Apply thresholds to the reduction worker's fresh float64 buffer.

    Unlike :func:`_apply_thresholds`, this narrow seam mutates ``image``.  Its
    only production caller has just created the array with
    ``raw_image_arr.astype(float)``, so the raw detector values retained for
    saturation masking and thumbnail correction cannot be changed.  Keeping
    the ownership requirement explicit preserves the copy-based helper's
    behavior for any diagnostic callers.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.dtype(float)
        or not image.flags.owndata
        or not image.flags.writeable
    ):
        raise ValueError(
            "owned threshold image must be a writable owning float64 ndarray"
        )
    if plan.threshold_min is None and plan.threshold_max is None:
        return image
    return _apply_threshold_bounds_in_place(image, plan)


def _apply_threshold_bounds_in_place(
    out: np.ndarray,
    plan: ReductionPlan,
) -> np.ndarray:
    bad = _threshold_mask(out, plan)
    if bad is not None:
        out[bad] = np.nan
    return out


def _threshold_mask(values: np.ndarray, plan: ReductionPlan) -> np.ndarray | None:
    if plan.threshold_min is None and plan.threshold_max is None:
        return None
    bad = np.zeros(values.shape, dtype=bool)
    if plan.threshold_min is not None:
        bad |= values < float(plan.threshold_min)
    if plan.threshold_max is not None:
        bad |= values > float(plan.threshold_max)
    return bad


def _subtract_background(
    image: np.ndarray,
    background: np.ndarray | float | None,
) -> np.ndarray:
    if background is None:
        return image
    bg = np.asarray(background, dtype=float)
    if bg.shape == () and float(bg) == 0.0:
        return image
    if bg.ndim > 0 and bg.shape != image.shape:
        raise ValueError(
            f"background shape {bg.shape} does not match image shape {image.shape}"
        )
    return image - bg


def _integration_azimuth_range(
    plan: "Integration1DPlan | Integration2DPlan",
) -> tuple[float, float] | None:
    # S-4: shared by the 2D cake and the 1D Mode-A chi branch -- both carry
    # azimuth_range + azimuth_offset, and both shift the input by -offset (raw
    # frame) and re-add +offset at output.
    if plan.azimuth_range is None:
        return None
    if not plan.azimuth_offset:
        return plan.azimuth_range
    lo, hi = plan.azimuth_range
    offset = float(plan.azimuth_offset)
    return lo - offset, hi - offset


def _native_azimuth_window(
    plan: "Integration1DPlan | Integration2DPlan", *, radial: bool,
) -> tuple[tuple[float, float] | None, float | None]:
    """The one native pyFAI call for ``plan``'s chi window: (raw range, whole turn or None).

    pyFAI wraps each endpoint into [-180, 180) and no pixel chi lies beyond, so a raw window
    past +-180 loses its wrapped part. A radial full turn admits every direction: Auto. A window
    inside one turn of [0, 360] is moved there by ``turn`` for an integrator whose discontinuity
    is at zero; the caller removes ``turn`` from a chi axis. Any other window keeps its call.
    """
    raw = _integration_azimuth_range(plan)
    if raw is None:
        return None, None
    if radial and plan.azimuth_range[1] - plan.azimuth_range[0] == 360.0:
        return None, None
    lo, hi = raw
    if -180.0 <= lo < hi <= 180.0:
        return raw, None
    turn = -360.0 * float(np.floor(lo / 360.0))
    if not lo < hi <= 360.0 - turn:
        return raw, None
    return (lo + turn, hi + turn), turn


def _windowed_integrator(
    integrators: "_ReductionIntegratorProvider", ai: Any, frame: Frame, shape: tuple[int, ...],
    plan: "Integration1DPlan | Integration2DPlan", *, radial: bool,
) -> tuple[Any, tuple[float, float] | None, float]:
    """``plan``'s integrator, raw chi range and the whole turn its chi axis carries."""
    window, turn = _native_azimuth_window(plan, radial=radial)
    if turn is None:
        return ai, window, 0.0
    return integrators.alternate(ai, frame, shape), window, turn


def _coerce_gi_1d_mode(mode: GI1DMode | str) -> GI1DMode:
    if isinstance(mode, GI1DMode):
        return mode
    aliases = {
        "qip": GI1DMode.Q_IP,
        "q_ip": GI1DMode.Q_IP,
        "qoop": GI1DMode.Q_OOP,
        "q_oop": GI1DMode.Q_OOP,
        "qtot": GI1DMode.Q_TOTAL,
        "q_total": GI1DMode.Q_TOTAL,
        "qtotal": GI1DMode.Q_TOTAL,
        "polar": GI1DMode.Q_TOTAL,
        "exit": GI1DMode.EXIT_ANGLE,
        "exit_angle": GI1DMode.EXIT_ANGLE,
        "chigi": GI1DMode.CHI_GI,
        "chi_gi": GI1DMode.CHI_GI,
        "chi": GI1DMode.CHI_GI,
    }
    key = str(mode).strip().lower()
    try:
        return aliases[key]
    except KeyError as exc:
        allowed = ", ".join(m.value for m in GI1DMode)
        raise ValueError(f"unknown GI 1D mode {mode!r}; expected one of {allowed}") from exc


def _coerce_gi_2d_mode(mode: GI2DMode | str) -> GI2DMode:
    if isinstance(mode, GI2DMode):
        return mode
    aliases = {
        "qip_qoop": GI2DMode.QIP_QOOP,
        "qip-qoop": GI2DMode.QIP_QOOP,
        "gi2d": GI2DMode.QIP_QOOP,
        "q_chi": GI2DMode.Q_CHI,
        "q-chi": GI2DMode.Q_CHI,
        "polar": GI2DMode.Q_CHI,
        "exit": GI2DMode.EXIT_ANGLES,
        "exit_angle": GI2DMode.EXIT_ANGLES,
        "exit_angles": GI2DMode.EXIT_ANGLES,
    }
    key = str(mode).strip().lower()
    try:
        return aliases[key]
    except KeyError as exc:
        allowed = ", ".join(m.value for m in GI2DMode)
        raise ValueError(f"unknown GI 2D mode {mode!r}; expected one of {allowed}") from exc


def _gi_terms_key(spec: Any, fi: Any, incident_angle: float, gi: GIMode, shape: tuple[int, ...],
                  energy_eV: float | None = None) -> tuple | None:
    """The exact identity of a frame's GI correction terms, or None when the geometry identity cannot be proven
    (a spline-distorted detector, or one whose configuration or geometry cannot be read)."""
    import json  # noqa: PLC0415
    detector = getattr(fi, "detector", None)
    if detector is None or getattr(detector, "splinefile", None):
        return None
    try:
        config = json.dumps(detector.get_config(), sort_keys=True, default=str)
        geometry = tuple(float(getattr(fi, name)) for name in
                         ("dist", "poni1", "poni2", "rot1", "rot2", "rot3", "wavelength"))
    except Exception:  # noqa: BLE001 - an unreadable identity simply disables reuse
        return None
    return (geometry, config, getattr(fi, "parallax", None) is not None, float(incident_angle),
            float(gi.tilt_angle), int(gi.sample_orientation), str(gi.gi_exit_angle_convention), spec.digest(),
            tuple(int(n) for n in shape[:2]), None if energy_eV is None else float(energy_eV))


def _build_gi_terms(spec: Any, fi: Any, incident_angle: float, gi: GIMode, shape: tuple[int, ...], *,
                    role: str = "fiber", energy_eV: float | None = None) -> Any:
    """Build a frame's GI correction terms on its fiber integrator; its pyFAI pose reset and unit read take the
    cold-geometry lock (pyFAI compiles unit formulas when the pose changes), its field evaluation does not."""
    from xrd_tools.corrections.grazing import gi_frame_terms  # noqa: PLC0415
    # pyFAI compiles unit formulas when the pose changes: only that part runs under the cold-geometry lock
    return gi_frame_terms(spec, fi, theta_deg=float(incident_angle), tilt_deg=float(gi.tilt_angle),
                          sample_orientation=int(gi.sample_orientation), shape=tuple(shape[:2]),
                          exit_angle_convention=gi.gi_exit_angle_convention, role=role, energy_eV=energy_eV,
                          geometry_lock=_PYFAI_COLD_GEOMETRY_LOCK)


def _frame_gi_terms(integrators: Any, spec: Any, fi: Any, incident_angle: float, gi: GIMode,
                    shape: tuple[int, ...], *, energy_eV: float | None = None) -> Any:
    """The frame's terms through its provider's cache, or built directly for a provider without one."""
    cached = getattr(integrators, "gi_terms", None)
    if callable(cached):
        return cached(spec, fi, incident_angle, gi, shape, energy_eV=energy_eV)
    return _build_gi_terms(spec, fi, incident_angle, gi, shape, energy_eV=energy_eV)


def _admitted_energies_eV(plan: Any) -> tuple[dict[int, float] | None, float | None]:
    """The plan's admitted acquisition energies in eV (V2-5): each listed frame's own (an energy scan) and the
    representative, or (None, None) when the plan carries no energy selection (a headless plan: the frame's
    wavelength then gives its energy)."""
    selection = (getattr(plan, "extra", None) or {}).get("energy_selection")
    if not isinstance(selection, Mapping):
        return None, None
    base = selection.get("energy_eV")
    base = None if base is None else float(base)
    if "frame_energies_eV" not in selection:
        return None, base
    return ({int(label): float(energy) for label, energy in
             zip(selection["frame_labels"], selection["frame_energies_eV"], strict=True)}, base)


def _frame_admitted_energy_eV(integrators: Any, plan: Any, label: int) -> float | None:
    """A frame's admitted energy in eV, on the same selection as its mapping wavelength (a frame an energy scan
    does not list takes the representative, as its wavelength does)."""
    admitted = getattr(integrators, "admitted_energy_eV", None)
    if callable(admitted):
        return admitted(label)
    energies, base = _admitted_energies_eV(plan)
    return base if energies is None else energies.get(int(label), base)


def _frame_gi_composed_flat(integrators: Any, terms: Any, user_flat: np.ndarray | None):
    composed = getattr(integrators, "gi_composed_flat", None)
    if callable(composed):
        return composed(terms, user_flat)
    from xrd_tools.corrections.grazing import corrected_weight_faults  # noqa: PLC0415
    flat = (np.array(terms.optical, dtype=np.float32, copy=True) if user_flat is None
            else np.asarray(user_flat, dtype=np.float64) * terms.optical)
    return flat, corrected_weight_faults(user_flat, flat)


#: The GI outputs refraction moves (DESIGN §3.5): q_oop, |q| and chi_GI; q_ip and the measured exit angles stay.
_REFRACTED_MODES = frozenset({"q_oop", "q_total", "chi_gi", "qip_qoop", "q_chi"})
#: Why a GI output under refraction is not refracted, as its applied state records it.
_UNREFRACTED_NOTES = {"q_ip": "refraction does not change q_ip",
                      "exit_angle": "measured angles; refraction not applied",
                      "exit_angles": "measured angles; refraction not applied"}


def _gi_refraction(terms: Any, spec: Any, mode: Any) -> tuple[float, float] | None:
    """The film's (delta, beta) at the frame's energy when this output is refracted, else None."""
    if terms is None or spec is None or not spec.refraction or str(getattr(mode, "value", mode)) not in _REFRACTED_MODES:
        return None
    return float(terms.film.delta), float(terms.film.beta)


def _gi_specular(raw: np.ndarray, fi: Any, plan: ReductionPlan, mask: np.ndarray | None, incident_angle: float):
    """A frame's specular check (DESIGN §3.6) on its accepted raw image: the geometric mask (the detector's own, the
    plan and frame masks) and, apart from the reduction's own value policy, the native saturation and invalid values,
    each taken on the search window only (nothing detector-sized is built)."""
    from xrd_tools.core.invalid import UINT32_CEILING, integer_saturation_ceiling, saturation_pixels  # noqa: PLC0415
    from xrd_tools.corrections.specular import specular_check  # noqa: PLC0415
    native = np.asarray(raw)
    shape = native.shape
    ceiling = integer_saturation_ceiling(native)
    try:
        detector_mask = getattr(getattr(fi, "detector", None), "mask", None)  # pyFAI's cached calc_mask()
    except Exception:  # noqa: BLE001 - as mask_with_detector: a detector without one masks nothing
        detector_mask = None
    parts = tuple(part for part in (detector_mask, mask) if part is not None and np.shape(part) == shape)

    def geometric(rows, cols):
        window = np.zeros((rows.stop - rows.start, cols.stop - cols.start), dtype=bool)
        for part in parts:
            window |= np.asarray(np.asarray(part)[rows, cols], dtype=bool)
        return window

    def invalid(rows, cols):
        window = native[rows, cols]
        return (window < 0) | (window >= UINT32_CEILING)

    def saturated(rows, cols):
        window = native[rows, cols]
        found = saturation_pixels(window, ceiling=ceiling)
        return found | (window >= plan.saturation) if plan.saturation is not None else found

    return specular_check(native, fi, theta_deg=float(incident_angle), tilt_deg=float(plan.gi.tilt_angle),
                          sample_orientation=int(plan.gi.sample_orientation),
                          geometric_mask=geometric, invalid_mask=invalid, saturated_mask=saturated)


def _validate_gi_weight_faults(
    faults: np.ndarray, horizon: np.ndarray, fi: Any, mask: np.ndarray | None, image: np.ndarray,
    dark: np.ndarray | None,
) -> None:
    """Reject faults on still-eligible pixels, using the same image and masks as the producer."""
    if not np.any(faults):
        return
    from xrd_tools.integrate.detector_mask import mask_with_detector  # noqa: PLC0415

    eligible_faults = faults & ~horizon
    combined = mask_with_detector(fi, mask)
    if combined is not None and np.shape(combined) == image.shape:
        eligible_faults &= ~np.asarray(combined, dtype=bool)
    eligible_faults &= np.isfinite(image)
    if dark is not None:
        eligible_faults &= np.isfinite(dark)
    if np.any(eligible_faults):
        raise ValueError("a GI correction weight is nonpositive or not finite on an admitted pixel")


def _gi_dispatch(terms: Any, spec: Any, base_mask: np.ndarray | None, *,
                 mode: Any = None) -> tuple[np.ndarray | None, float, dict]:
    """One GI output's (mask, footprint factor, applied state) under the Run's corrections.

    The horizon joins every optical output's mask. With refraction alone, only a refracted output takes the horizon.
    The footprint scales the producer's normalization.
    """
    if terms is None:
        return base_mask, 1.0, {}
    name = str(getattr(mode, "value", mode))
    refracted = bool(spec.refraction) and name in _REFRACTED_MODES
    mask = base_mask
    horizon = spec.optical or (spec.refraction and refracted)
    if horizon and terms.horizon is not None:
        mask = terms.horizon if base_mask is None else (base_mask | terms.horizon)
    coordinates = ("refracted" if refracted else _UNREFRACTED_NOTES.get(name, "measured") if spec.refraction
                   else "measured")
    applied = {"footprint": spec.footprint.model, "fresnel": spec.fresnel, "absorption": spec.absorption,
               "refraction": refracted, "horizon_excluded": bool(horizon), "coordinates": coordinates}
    return mask, float(terms.footprint_factor), applied


def _resolve_gi_incident_angle(frame: Frame | None, gi: GIMode) -> float:
    if gi.incident_angle is not None:
        return float(gi.incident_angle)
    if frame is not None and frame.geometry is not None:
        if frame.geometry.incident_angle is not None:
            return float(frame.geometry.incident_angle)
    if frame is not None and gi.incidence_motor:
        value = _metadata_get_case_insensitive(frame.metadata, gi.incidence_motor)
        try:
            angle = float(value)
        except (TypeError, ValueError) as exc:
            raise GIFrameMotorError(
                f"Frame {frame.index} cannot resolve GI incident angle from "
                f"metadata motor {gi.incidence_motor!r}."
            ) from exc
        if np.isfinite(angle):
            return angle
        raise GIFrameMotorError(
            f"Frame {frame.index} has no finite GI incident angle from metadata motor {gi.incidence_motor!r}."
        )
    detail = (
        f"Frame {frame.index} " if frame is not None else ""
    )
    raise ValueError(
        detail
        + "GI reduction requires GIMode.incident_angle, "
        "Frame.geometry.incident_angle, or GIMode.incidence_motor metadata."
    )


def _gi_plan_extra(
    plan: Integration1DPlan | Integration2DPlan,
    normalization_factor: float | None,
) -> dict[str, Any]:
    extra = dict(plan.extra)
    if plan.error_model is not None:
        extra.setdefault("error_model", plan.error_model)
    if plan.polarization_factor is not None:
        extra.setdefault("polarization_factor", plan.polarization_factor)
    if normalization_factor is not None:
        extra.setdefault("normalization_factor", normalization_factor)
    return extra


def _gi_footprint_normalized(extra: dict[str, Any], footprint_factor: float) -> dict[str, Any]:
    """``extra`` with the effective producer normalization (explicit extra, then the monitor, then unity) times
    the GI footprint factor (GI-CORRECTIONS-1222); unchanged when there is no footprint correction."""
    if footprint_factor == 1.0:
        return extra
    effective = extra.get("normalization_factor")
    extra["normalization_factor"] = (1.0 if effective is None else float(effective)) * float(footprint_factor)
    return extra


def _run_gi_1d(
    image: np.ndarray,
    fi: Any,
    plan: Integration1DPlan,
    gi: GIMode,
    *,
    mask: np.ndarray | None,
    incident_angle: float,
    normalization_factor: float | None,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    footprint_factor: float = 1.0,
    refraction: tuple[float, float] | None = None,
) -> IntegrationResult1D:
    extra = _gi_footprint_normalized(_gi_plan_extra(plan, normalization_factor), footprint_factor)
    for name, value in (("flat", flat), ("dark", dark)):
        if value is not None:
            extra[name] = value
    npt_oop = extra.pop("npt_oop", gi.npt_oop if gi.npt_oop is not None else plan.npt)
    common = dict(
        npt=plan.npt,
        method=gi.method,
        mask=mask,
        radial_range=plan.radial_range,
        azimuth_range=plan.azimuth_range,
        incident_angle=incident_angle,
        tilt_angle=gi.tilt_angle,
        sample_orientation=gi.sample_orientation,
    )
    if gi.mode_1d is GI1DMode.Q_IP:
        # integrate_gi_1d's ``unit`` is the out-of-plane axis (the window, q_oop); its in-plane
        # axis, the cut's, is q_ip by default
        return integrate_gi_1d(
            image,
            fi,
            npt_oop=npt_oop,
            vertical_integration=False,
            **common,
            **extra,
        )
    if gi.mode_1d is GI1DMode.Q_OOP:
        return integrate_gi_1d(
            image,
            fi,
            unit="qoop_A^-1",
            npt_oop=npt_oop,
            vertical_integration=True,
            refraction=refraction,
            **common,
            **extra,
        )
    if gi.mode_1d is GI1DMode.EXIT_ANGLE:
        return integrate_gi_exitangles_1d(
            image,
            fi,
            gi_exit_angle_convention=gi.gi_exit_angle_convention,
            **common,
            **extra,
        )
    if gi.mode_1d is GI1DMode.CHI_GI:
        # Azimuthal profile: I vs χ_GI over a q_total band.  ``common`` passes
        # npt=plan.npt as the χ_GI output-bin count; the second pts box (npt_oop)
        # is the q_total sampling across the integrated band.
        return integrate_gi_azimuthal_1d(
            image,
            fi,
            npt_q=npt_oop,
            refraction=refraction,
            **common,
            **extra,
        )
    return integrate_gi_polar_1d(
        image,
        fi,
        unit=plan.unit,
        refraction=refraction,
        **common,
        **extra,
    )


def _run_gi_2d(
    image: np.ndarray,
    fi: Any,
    plan: Integration2DPlan,
    gi: GIMode,
    *,
    mask: np.ndarray | None,
    incident_angle: float,
    normalization_factor: float | None,
    flat: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    footprint_factor: float = 1.0,
    refraction: tuple[float, float] | None = None,
) -> IntegrationResult2D:
    extra = _gi_footprint_normalized(_gi_plan_extra(plan, normalization_factor), footprint_factor)
    for name, value in (("flat", flat), ("dark", dark)):
        if value is not None:
            extra[name] = value
    # The qip/qoop output ranges ride in plan.extra as x_range/y_range; they
    # are only meaningful for the QIP_QOOP transform.  Pop them BEFORE
    # branching so they never leak into pyFAI's polar/exit-angle calls as
    # unknown kwargs (pyFAI warns 'wrong or deprecated' and IGNORES them).
    x_range = extra.pop("x_range", plan.radial_range)
    y_range = extra.pop("y_range", plan.azimuth_range)
    common = dict(
        npt_rad=plan.npt_rad,
        npt_azim=plan.npt_azim,
        method=gi.method,
        mask=mask,
        incident_angle=incident_angle,
        tilt_angle=gi.tilt_angle,
        sample_orientation=gi.sample_orientation,
    )
    # GI ignores plan.azimuth_offset (Vivek, Jun 10): the chi offset is a
    # TRANSMISSION display convention (rotate the cake's chi origin).  In GI
    # the requested window goes to FiberIntegrator's polar/exit-angle/q-space
    # grids directly -- shifting it by the transmission offset displaced the
    # integrated wedge by 90 deg (GUI default) and, for qip_qoop, applied a
    # chi ANGLE offset to a q-space range.
    if gi.mode_2d is GI2DMode.Q_CHI:
        return integrate_gi_polar(
            image,
            fi,
            unit=plan.unit,
            radial_range=plan.radial_range,
            azimuth_range=plan.azimuth_range,
            refraction=refraction,
            **common,
            **extra,
        )
    if gi.mode_2d is GI2DMode.EXIT_ANGLES:
        return integrate_gi_exitangles(
            image,
            fi,
            gi_exit_angle_convention=gi.gi_exit_angle_convention,
            unit=plan.unit,
            radial_range=plan.radial_range,
            azimuth_range=plan.azimuth_range,
            **common,
            **extra,
        )
    return integrate_gi_2d(
        image,
        fi,
        unit=_qip_qoop_unit(plan.unit),
        radial_range=x_range,
        azimuth_range=y_range,
        refraction=refraction,
        **common,
        **extra,
    )


def _qip_qoop_unit(unit: str | None) -> str:
    """Return a valid in-plane FiberIntegrator unit for qip/qoop maps.

    GUI state can legitimately carry a stale standard-AI unit such as
    ``q_A^-1`` when a user switches into GI qip/qoop mode.  Treat that as an
    unspecified GI unit and fall back to the FiberIntegrator default instead
    of letting pyFAI fail deep in unit parsing.
    """
    text = str(unit or "").strip()
    if text.startswith("qip_"):
        return text
    return "qip_A^-1"


def _snapshot_plan_mask(plan: ReductionPlan) -> ReductionPlan:
    """Detach the static mask synchronously at session construction."""
    mask = plan.mask
    if mask is None:
        return plan
    values = mask.values if isinstance(mask, MaskSpec) else mask
    owned = np.array(values, copy=True, order="K")
    owned.setflags(write=False)
    snapshot = MaskSpec(owned) if isinstance(mask, MaskSpec) else owned
    return replace(plan, mask=snapshot)


def _cached_mask_for_shape(
    mask: np.ndarray | MaskSpec | None,
    image_shape: tuple[int, int],
    name: str,
    cache: dict[tuple[int, int], np.ndarray | None],
) -> np.ndarray | None:
    if mask is None:
        return None
    if image_shape not in cache:
        resolved = _as_bool_mask(mask, name, image_shape=image_shape)
        if resolved.shape != image_shape:
            raise ValueError(
                f"{name} shape {resolved.shape} does not match image shape {image_shape}"
                ". Check that the PONI calibration detector and any selected mask "
                "match the image dimensions."
            )
        # Session plans were detached synchronously; direct/private callers get
        # the same first-resolved immutable ownership at this boundary.
        if (
            resolved.dtype == np.dtype(bool)
            and resolved.flags.c_contiguous
            and not resolved.flags.writeable
        ):
            owned = resolved
        else:
            owned = np.array(resolved, dtype=bool, order="C", copy=True)
            owned.setflags(write=False)
        cache[image_shape] = owned
    return cache[image_shape]


def _combined_mask(
    plan_mask: np.ndarray | None,
    frame_mask: np.ndarray | MaskSpec | None,
    image_shape: tuple[int, int],
    frame_mask_cache: dict[tuple[int, tuple[int, int]], tuple[Any, np.ndarray | None]] | None = None,
) -> np.ndarray | None:
    frame_mask = _cached_frame_mask_for_shape(
        frame_mask,
        image_shape,
        frame_mask_cache,
    )
    if plan_mask is not None and plan_mask.shape != image_shape:
        raise ValueError(
            f"ReductionPlan.mask shape {plan_mask.shape} does not match "
            f"image shape {image_shape}"
        )
    if frame_mask is not None and frame_mask.shape != image_shape:
        raise ValueError(
            f"Frame.mask shape {frame_mask.shape} does not match image shape {image_shape}"
        )
    if plan_mask is None:
        return frame_mask
    if frame_mask is None:
        return plan_mask
    return plan_mask | frame_mask


def _cached_frame_mask_for_shape(
    mask: np.ndarray | MaskSpec | None,
    image_shape: tuple[int, int],
    cache: dict[tuple[int, tuple[int, int]], tuple[Any, np.ndarray | None]] | None,
) -> np.ndarray | None:
    if mask is None:
        return None
    if not isinstance(mask, MaskSpec) or cache is None:
        return _as_bool_mask(mask, "Frame.mask", image_shape=image_shape)
    owner = mask.values
    key = (id(owner), image_shape)
    cached = cache.get(key)
    if cached is not None and cached[0] is owner:
        return cached[1]
    resolved = _as_bool_mask(mask, "Frame.mask", image_shape=image_shape)
    cache[key] = (owner, resolved)
    return resolved


# S8: fallback warn-state for direct (sessionless) calls.  Sessions own
# their per-scan set — see ReductionSession._warned_monitor_keys — so a dead
# monitor warns once per SCAN, not once per process.  A bad monitor means
# frames are written UN-normalized, which must not be silent.
_warned_monitor_keys: set[str] = set()


def _normalization_for(
    frame: Frame,
    plan: Integration1DPlan | Integration2DPlan,
    warned_keys: set[str] | None = None,
    *,
    strict: StrictPolicy | None = None,
) -> float | None:
    if frame.normalization_factor is not None:
        return float(frame.normalization_factor)
    if plan.monitor_key is not None:
        key = plan.monitor_key
        # S-6: delegate lookup + guard to the ONE canonical resolver
        # (case-insensitive; rejects missing/zero/negative/non-finite) so the
        # reduction spine and the GUI mirror never disagree about whether a frame
        # is normalized.  The exact/upper/lower lookup here missed MIXED-case
        # monitor keys -> the spine wrote UN-normalized data while ``map_norm``
        # claimed normalization (and it accepted negatives the resolver rejects).
        norm = resolve_monitor_norm(frame.metadata, key)
        if norm is not None:
            return norm
        value = _metadata_get_case_insensitive(frame.metadata, key)
        # S8: the monitor was configured but unusable — the frame is about to
        # be written UN-normalized.  D7 loud: RAISE so a scripted/batch run
        # fails instead of silently persisting un-normalized data; graceful
        # keeps the warn-once below.
        if strict is not None and strict.missing_normalization:
            raise MissingNormalizationError(
                f"monitor {key!r} is missing/zero/non-finite on frame "
                f"{frame.index} (value={value!r}); the frame would be written "
                f"UN-normalized.  Pass StrictPolicy.graceful() to allow it."
            )
        # Warn once per monitor key per scan (not per frame: a dead monitor on
        # a 10k-frame scan must not emit 10k warnings; per scan, not per
        # process: the next scan's dead monitor must not be silenced by this
        # one's).  set.add is GIL-atomic; a racing double-warn is harmless.
        warned = _warned_monitor_keys if warned_keys is None else warned_keys
        if key not in warned:
            warned.add(key)
            warnings.warn(
                f"monitor {key!r} is missing/zero/non-finite on frame "
                f"{frame.index} (value={value!r}); affected frames are "
                f"written UN-normalized.  (Warned once per monitor key "
                f"per scan.)",
                RuntimeWarning, stacklevel=2,
            )
    return None


def _validate_frame_inputs(
    frame: Frame,
    image_shape: tuple[int, int],
    frame_mask_cache: dict[tuple[int, tuple[int, int]], tuple[Any, np.ndarray | None]] | None = None,
) -> None:
    if frame.background is not None:
        bg = np.asarray(frame.background)
        if bg.ndim > 0 and bg.shape != image_shape:
            raise ValueError(
                f"Frame {frame.index} background shape {bg.shape} does not "
                f"match image shape {image_shape}"
            )
    if frame.mask is not None:
        mask = _cached_frame_mask_for_shape(
            frame.mask,
            image_shape,
            frame_mask_cache,
        )
        if mask.shape != image_shape:
            raise ValueError(
                f"Frame {frame.index} mask shape {mask.shape} does not "
                f"match image shape {image_shape}"
            )


def _as_bool_mask(
    mask: np.ndarray | MaskSpec | None,
    name: str,
    *,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray | None:
    if mask is None:
        return None
    if isinstance(mask, MaskSpec):
        if image_shape is None:
            raise ValueError(f"{name} requires image shape to resolve MaskSpec.")
        return mask.to_bool(image_shape)
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D boolean mask; got shape {arr.shape}")
    return arr.astype(bool, copy=False)


def _metadata_get_case_insensitive(metadata: dict[str, Any], key: str) -> Any:
    if key in metadata:
        return metadata[key]
    key_lower = key.lower()
    for candidate, value in metadata.items():
        if str(candidate).lower() == key_lower:
            return value
    return None


def _emit(
    cb: ProgressCallback | None,
    scan_name: str,
    stage: str,
    frame_index: int | None,
    completed: int,
    total: int,
) -> None:
    if cb is not None:
        cb(ReductionProgress(scan_name, stage, frame_index, completed, total))


def _sink_path(sink: ReductionSink) -> Path | None:
    if isinstance(sink, CompositeSink):
        for child in sink.sinks:
            path = _sink_path(child)
            if path is not None:
                return path
    path = getattr(sink, "path", None)
    return path if isinstance(path, Path) else None


def _sink_is_memory_only(sink: ReductionSink) -> bool:
    """Whether a sink leaves ``ReductionResult.frames`` as the only product."""
    if isinstance(sink, MemorySink):
        return True
    if isinstance(sink, CompositeSink):
        return all(_sink_is_memory_only(child) for child in sink.sinks)
    return False


def _iter_reduction_chunks(
    source: Scan | FrameSource,
    scan: Scan,
    chunk_size: int,
    plan: ReductionPlan | None = None,
) -> Iterator[tuple[list[Frame], list[np.ndarray | None]]]:
    """Yield scan frames paired with optional source-loaded image arrays.

    ``run_reduction`` materializes every source into a canonical ``Scan`` so
    geometry, metadata, and writer provenance are uniform.  The actual pixels
    should still come from ``FrameSource.iter_chunks`` when available: NeXus
    and Eiger sources can then hold one file handle and read a contiguous stack
    slice instead of reopening the file once per frame.
    """

    frame_by_index = {int(frame.index): frame for frame in scan.frames}
    if not isinstance(source, Scan):
        statistics_iterator = getattr(source, "iter_point_statistics", None)
        if callable(statistics_iterator) and getattr(source, "point_image_policy", None) is not None and plan is not None:
            for statistics, labels in statistics_iterator(chunk_size, poisson=_wants_poisson(plan), native_transform=lambda native: _condition_point_operand(native, plan)):
                frames = [frame_by_index[int(label)] for label in labels]
                for frame, result in zip(frames, statistics):
                    frame.point_statistics_loader = None
                    frame.point_variance = result.variance
                    frame.point_exposure_multiplier = result.exposure_multiplier
                yield frames, [result.signal for result in statistics]
            return
        iter_chunks = getattr(source, "iter_chunks", None)
        if callable(iter_chunks):
            for images, labels in iter_chunks(chunk_size):
                frame_labels = [int(label) for label in labels]
                chunk_frames = []
                for label in frame_labels:
                    try:
                        chunk_frames.append(frame_by_index[label])
                    except KeyError as exc:
                        raise ValueError(
                            f"source yielded frame {label}, which is not present "
                            f"in materialized scan {scan.name!r}"
                        ) from exc
                yield chunk_frames, _chunk_images_as_list(images, frame_labels)
            return

    for start in range(0, len(scan.frames), chunk_size):
        chunk_frames = scan.frames[start:start + chunk_size]
        yield chunk_frames, [None] * len(chunk_frames)


def _chunk_images_as_list(images: Any, labels: list[int]) -> list[np.ndarray]:
    """Normalize a source chunk payload into one image per label."""

    if len(labels) == 1:
        arr = np.asarray(images)
        if arr.ndim == 2:
            return [arr]

    if isinstance(images, np.ndarray):
        if images.shape[0] != len(labels):
            raise ValueError(
                f"source chunk returned {images.shape[0]} images for "
                f"{len(labels)} frame labels"
            )
        return [np.asarray(images[i]) for i in range(len(labels))]

    out = [np.asarray(image) for image in images]
    if len(out) != len(labels):
        raise ValueError(
            f"source chunk returned {len(out)} images for {len(labels)} frame labels"
        )
    return out


def _clear_source_frame_image(source: Scan | FrameSource, index: int) -> None:
    """Best-effort hook for sources that own mutable image caches."""

    clear = getattr(source, "clear_frame_image", None)
    if callable(clear):
        clear(int(index))


def _coerce_sink(
    sink: ReductionSink | Iterable[ReductionSink] | None,
) -> ReductionSink:
    if sink is None:
        return MemorySink()
    if hasattr(sink, "begin") and hasattr(sink, "write") and hasattr(sink, "finish"):
        return sink  # type: ignore[return-value]
    sinks = tuple(sink)
    if not sinks:
        return MemorySink()
    if len(sinks) == 1:
        return sinks[0]
    return CompositeSink(sinks)


def _coerce_to_scan(source: Scan | FrameSource) -> Scan:
    if isinstance(source, Scan):
        return source
    to_scan = getattr(source, "to_scan", None)
    if callable(to_scan):
        kwargs = {}
        for name in (
            "poni",
            "integrator",
            "metadata",
            "energy",
            "wavelength",
            "motors",
            "output_path",
            "sample_name",
            "extra",
        ):
            if hasattr(source, name):
                kwargs[name] = getattr(source, name)
        return to_scan(**kwargs)
    if not hasattr(source, "frame_indices") or not hasattr(source, "load_frame"):
        raise TypeError(f"object does not implement FrameSource: {type(source)!r}")

    frames: list[Frame] = []
    for idx in source.frame_indices:
        metadata_for = getattr(source, "metadata_for", None)
        metadata = metadata_for(idx) if callable(metadata_for) else {}
        frames.append(
            Frame(
                index=int(idx),
                metadata=dict(metadata or {}),
                loader=lambda frame, src=source, label=int(idx): src.load_frame(label),
            )
        )
    return Scan(getattr(source, "name", "source"), frames)
