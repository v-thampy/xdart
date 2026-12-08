"""Exact, blocking headless operation for one standalone Stitch artifact.

The generic module transaction owns source and output custody.  This module
adds the Stitch-specific boundary: bounded geometry assets, a canonical plan,
cooperative frame-load cancellation, deterministic provenance, and strict
post-commit payload admission.
"""

from __future__ import annotations

import builtins
from collections.abc import Callable, Mapping
from contextlib import contextmanager, ExitStack
from dataclasses import InitVar, dataclass, field, replace
from enum import Enum
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import stat
import threading

import numpy as np

from xrd_tools.corrections.normalization import BeamNormalizationRefused, frame_divisors, records_transmission
from xrd_tools.analysis.module_transaction import (
    MetadataColumnSelector,
    ModuleArtifactOutput,
    ModuleArtifactRefused,
    ModuleDisposition,
    ModuleKind,
    ModuleOperationRequest,
    ModuleOutputRequest,
    ModuleProgress,
    ModuleSourceReceipt,
    ModuleSourceGroupReceipt,
    ModuleTerminalResult,
    admit_module_artifact,
    refusal_diagnostic,
    module_artifact_request,
    module_plan_fingerprint,
    module_provenance_digest,
    xu_stitch_module_request,
    _native_stitch_module_request,
)
from xrd_tools.analysis.plans import (
    StitchCancelled,
    StitchPlan,
    run_stitch,
    stitch_frame_signal,
)
from xrd_tools.analysis.scan_operations import (
    AnalysisDisposition,
    AnalysisSourceLeaseRefused,
    MetadataTablePlan,
    metadata_table_physical_names,
    requalified_analysis_source,
    run_metadata_table,
)
from xrd_tools.analysis.xu_stitch_calibration import (
    XuStitchCalibrationRefused,
    XuStitchCalibrationReceipt,
    revalidate_xu_stitch_calibration,
)
from xrd_tools.core.containers import IntegrationResult1D, IntegrationResult2D
from xrd_tools.core.geometry import AngleMapping, Diffractometer, ImageOrientation
from xrd_tools.core.geometry.camera import DetectorCamera, mounting_description, stitch_camera, stitch_orientation
from xrd_tools.core.geometry.stacked_arm import TURNED_DETECTOR_KEY
from xrd_tools.core.scan import SourceKind
from xrd_tools.core.staging import reduction_worker_cap
from xrd_tools.sources.composite import CompositeFrameSource
from xrd_tools.io.analysis_artifact import (
    ANALYSIS_SCHEMA_VERSION_STITCH_NEUTRAL,
    ANALYSIS_SCHEMA_VERSION_XU_STITCH_NEUTRAL,
    ANALYSIS_SCHEMA_VERSION_STITCH_NATIVE,
    ANALYSIS_SCHEMA_VERSION_XU_STITCH_NATIVE,
    AnalysisArtifactCleanupPending,
    AnalysisArtifactKind,
    AnalysisArtifactPayload,
    AnalysisArtifactProjectionInvalid,
    _project_analysis_artifact_result_v1_compat,
    analysis_execution_attestation_digest,
    project_analysis_artifact_result,
    read_analysis_artifact,
    stitch_record_identity,
)
from xrd_tools.io.stitch_record import write_stitch_projection
from xrd_tools.io.stat_identity import identity_ctime_ns
from xrd_tools.integrate.frame_screen import FrameScreen, FrameScreenPolicy
from xrd_tools.integrate.multi import StitchDiagnostics
from xrd_tools.integrate.stitch_conditioning import StitchConditioning
from xrd_tools.integrate.stitch_gi import StitchGI, native_stitch_holds
from xrd_tools.analysis.stitch_native import (
    capture_mask, revalidate_mask, native_mask, native_plan_identity,
    native_provenance, capture_callback, geometry_facts, label_saturation,
    capture_detector_image, native_detector_image, native_detector_mask, native_gap_mask, label_scans,
    native_frame_members,
)
from xrd_tools.corrections.hot_pixels import DEFAULT_UNCHANGED_FRAMES, BadPixelPolicy
from xrd_tools.corrections.detector import DEFAULT_MIN_FLAT_FRACTION
from xrd_tools.corrections.stack import CorrectionStack
from xrd_tools.integrate.xu_stitch import (
    XuStitchCancelled,
    XuStitchEffectiveGeometryProjection,
    XuStitchScienceObservations,
    XuStitchScienceRefused,
    resolve_xu_stitch_effective_geometry,
    run_xu_hist_stitch_1d,
    xu_stitch_frame_signal,
)
from xrd_tools.core.geometry.xu_runtime import (
    XuRuntimeRequirements,
    XuRuntimeUnsupported,
    xu_runtime_session,
)
from xrd_tools.sources.base import BaseFrameSource


_MAX_GEOMETRY_BYTES = 1 << 20
_MAX_MANIFEST_BYTES = 512 << 10
_MAX_CONTRIBUTIONS = 4096
_MAX_MANIFEST_FILES = 8192
_MAX_JSON_DEPTH = 32
_MAX_JSON_NODES = 65_536
_MAX_AXIS_POINTS = 1_000_000
_MAX_2D_POINTS = 64_000_000
_GEOMETRY_FACTORY = object()
_REQUEST_FACTORY = object()
#: prepare_stitch_operation's own claim: it derived the manifest and provenance from the same receipt and
#: admitted tables just before, so the request does not derive them again (PERF-STITCH-1). Any other
#: construction re-derives them.
_PREPARED_REQUEST_FACTORY = object()
#: Where the sample sits relative to a stacked arm's calibrated sample offset.
SAMPLE_POSITIONS = ("calibrated", "rotation_axis")
#: pyFAI error models a MultiGeometry Stitch may request (None = no sigma).
STITCH_ERROR_MODELS = (None, "poisson")


logger = logging.getLogger(__name__)

class StitchGeometryKind(str, Enum):
    PYFAI_GONIOMETER_JSON = "pyfai_goniometer_json"
    PONI = "poni"


class StitchOperationRefused(ValueError):
    """An input could not be admitted as the requested Stitch operation."""

    def __init__(self, code: str, message: str | None = None):
        self.code = code
        super().__init__(message or code)


class StitchOperationVerificationError(RuntimeError):
    """A committed output could not be strictly re-admitted for presentation."""

    def __init__(self, execution: "StitchOperationExecution", message: str):
        self.execution = execution
        super().__init__(message)


class StitchOperationCleanupPending(AnalysisArtifactCleanupPending):
    """Retryable cleanup retaining the exact Stitch execution owner."""

    def __init__(self, execution: "StitchOperationExecution"):
        self.execution = execution
        super().__init__(execution.output_snapshot)

    def retry_cleanup(self) -> "StitchOperationResult":
        return self.execution.retry_cleanup()


def _sha256(value: object, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise TypeError(f"{name} must be lowercase SHA-256 hex")
    return value


def _file_state(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        value.st_mode,
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        identity_ctime_ns(value.st_ctime_ns),
    )


def _failure_diagnostic(error: BaseException) -> str:
    try:
        message = str(error)
    except BaseException:
        message = "exception message unavailable"
    kind = type(error)
    return f"{kind.__module__}.{kind.__qualname__}: {message}"[:4096]


def _motor_mapping(value: object) -> tuple[tuple[str, str], ...]:
    if type(value) is not tuple:
        raise TypeError("source motor mapping must be an exact tuple")
    items: list[tuple[str, str]] = []
    for item in value:
        if (
            type(item) is not tuple
            or len(item) != 2
            or any(type(part) is not str or not part or part.strip() != part for part in item)
        ):
            raise TypeError("source motor mapping entries must be exact string pairs")
        items.append(item)
    result = tuple(items)
    if (
        result != tuple(sorted(result))
        or len({left for left, _right in result}) != len(result)
        or len({right for _left, right in result}) != len(result)
    ):
        raise ValueError("source motor mapping must be sorted and one-to-one")
    return result


def _motor_references(value: object) -> tuple[tuple[str, float], ...]:
    if type(value) is not tuple:
        raise TypeError("PONI motor references must be an exact tuple")
    items: list[tuple[str, float]] = []
    for item in value:
        if (
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not str
            or not item[0]
            or item[0].strip() != item[0]
            or type(item[1]) not in {int, float}
            or not math.isfinite(float(item[1]))
        ):
            raise TypeError(
                "PONI motor references must be exact finite name/value pairs"
            )
        items.append((item[0], float(item[1])))
    result = tuple(items)
    if result != tuple(sorted(result)) or len({name for name, _ in result}) != len(result):
        raise ValueError("PONI motor references must be sorted and unique")
    return result


def _range(value: object, name: str, *, required: bool) -> tuple[float, float] | None:
    if value is None:
        if required:
            raise ValueError(f"{name} is required")
        return None
    if (
        type(value) is not tuple
        or len(value) != 2
        or any(type(item) not in {int, float} for item in value)
        or any(not math.isfinite(float(item)) for item in value)
        or float(value[0]) >= float(value[1])
    ):
        raise ValueError(f"{name} must be a finite ordered pair")
    return float(value[0]), float(value[1])


def _json_position_names(value: Mapping[str, object]) -> tuple[str, ...]:
    transformation = value.get("trans_function")
    if type(transformation) is not dict:
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED",
            "goniometer JSON has no exact transformation object",
        )
    raw_positions = transformation.get("pos_names")
    if (
        type(raw_positions) is not list
        or not 1 <= len(raw_positions) <= 32
        or any(
            type(name) is not str
            or not name
            or name.strip() != name
            or len(name) > 128
            for name in raw_positions
        )
        or len(set(raw_positions)) != len(raw_positions)
    ):
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED",
            "goniometer JSON position names are invalid",
        )
    top_level = value.get("pos_names")
    if top_level is not None and top_level != raw_positions:
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED",
            "goniometer JSON position-name declarations disagree",
        )
    return tuple(raw_positions)


def _turned_window_record(detector: str, config: dict, turned: object) -> bool:
    """A quarter-turned model's record names exactly that model turned (``is_turned_window_record``)."""
    from xrd_tools.integrate.turned_detector import is_turned_window_record

    return is_turned_window_record(detector, config, turned)


def _json_mapping(raw: bytes) -> dict[str, object]:
    def no_duplicates(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    try:
        value = json.loads(
            raw.decode("utf-8-sig", errors="strict"),
            object_pairs_hook=no_duplicates,
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (UnicodeError, ValueError, json.JSONDecodeError, RecursionError) as error:
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED", "goniometer JSON could not be parsed"
        ) from error
    if type(value) is not dict:
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED", "goniometer JSON must contain one object"
        )
    stack: list[tuple[object, int]] = [(value, 0)]
    nodes = 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_JSON_NODES or depth > _MAX_JSON_DEPTH:
            raise StitchOperationRefused(
                "GEOMETRY_PARSE_FAILED", "goniometer JSON exceeds structural bounds"
            )
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str or len(key) > 4096:
                    raise StitchOperationRefused(
                        "GEOMETRY_PARSE_FAILED", "goniometer JSON key is invalid"
                    )
                stack.append((child, depth + 1))
        elif type(item) is list:
            stack.extend((child, depth + 1) for child in item)
        elif type(item) in {int, float}:
            try:
                finite = math.isfinite(float(item))
            except OverflowError:
                finite = False
            if not finite:
                raise StitchOperationRefused(
                    "GEOMETRY_PARSE_FAILED", "goniometer JSON number is non-finite"
                )
        elif type(item) is str:
            if len(item) > 65_536:
                raise StitchOperationRefused(
                    "GEOMETRY_PARSE_FAILED", "goniometer JSON string is oversized"
                )
        elif item is not None and type(item) is not bool:
            raise StitchOperationRefused(
                "GEOMETRY_PARSE_FAILED", "goniometer JSON value is unsupported"
            )
    detector = value.get("detector")
    config = value.get("detector_config")
    turned = value.get(TURNED_DETECTOR_KEY)
    if (
        type(detector) is not str
        or not detector
        or len(detector) > 128
        or any(mark in detector for mark in ("\0", "/", "\\", "://"))
        or type(config) is not dict
        # a registered model; or, for a quarter-turned one, exactly that model turned (AUD-9 stage 2b item 8)
        or not (set(config) <= {"orientation", "binning"} if turned is None
                else _turned_window_record(detector, config, turned))
    ):
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED", "goniometer detector configuration is unsafe"
        )
    orientation = config.get("orientation", 3)
    if type(orientation) is not int or orientation not in range(1, 5):
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED", "detector orientation must be 1 through 4"
        )
    if "binning" in config and (
        type(config["binning"]) not in {list, tuple}
        or len(config["binning"]) != 2
        or any(type(item) is not int or item < 1 for item in config["binning"])
    ):
        raise StitchOperationRefused(
            "GEOMETRY_PARSE_FAILED", "detector binning must contain two positive integers"
        )
    _json_position_names(value)
    return value


@dataclass(frozen=True, slots=True)
class StitchGeometryInput:
    path: str | Path
    kind: StitchGeometryKind
    expected_sha256: str | None = None
    source_motors: tuple[tuple[str, str], ...] = ()
    reference_motor_positions: tuple[tuple[str, float], ...] = ()
    image_rotation: int = 0
    base_preset: str = "psic"
    #: the frames are also mirrored left-right after the rotation: a mirrored detector camera's
    #: transform into Stitch's frame (``camera.stitch_orientation``)
    image_flip: bool = False

    def __post_init__(self) -> None:
        if type(self.kind) is not StitchGeometryKind:
            raise TypeError("geometry kind must be exact StitchGeometryKind")
        try:
            path = os.path.abspath(os.path.expanduser(os.fspath(self.path)))
        except TypeError as error:
            raise TypeError("geometry path must be path-like") from error
        suffix = Path(path).suffix.casefold()
        expected_suffix = (
            ".json"
            if self.kind is StitchGeometryKind.PYFAI_GONIOMETER_JSON
            else ".poni"
        )
        if suffix != expected_suffix:
            raise ValueError(f"geometry path must end in {expected_suffix}")
        if self.expected_sha256 is not None:
            _sha256(self.expected_sha256, "expected geometry digest")
        motors = _motor_mapping(self.source_motors)
        references = _motor_references(self.reference_motor_positions)
        if not motors:
            raise ValueError("Stitch geometry requires an explicit source motor mapping")
        if self.kind is StitchGeometryKind.PYFAI_GONIOMETER_JSON and references:
            raise ValueError("fitted goniometer JSON cannot carry PONI references")
        # A single detector arm (a fourc/twoc 2θ) maps its one moving circle, del
        # (vertical) or nu (horizontal); the other is held at zero.
        if self.kind is StitchGeometryKind.PONI and (
            {name for name, _source in motors} not in ({"del", "nu"}, {"del"}, {"nu"})
            or {name for name, _value in references} != {name for name, _source in motors}
        ):
            raise ValueError(
                "PONI geometry requires del and/or nu source mappings and reference positions"
            )
        if type(self.image_rotation) is not int or self.image_rotation not in {0, 90, 180, 270}:
            raise ValueError("image rotation must be an exact 0/90/180/270 integer")
        if type(self.image_flip) is not bool:
            raise ValueError("image flip must be an exact boolean")
        if self.base_preset != "psic":
            raise ValueError("S1 supports only the canonical psic base preset")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "source_motors", motors)
        object.__setattr__(self, "reference_motor_positions", references)


@dataclass(eq=False, frozen=True, slots=True)
class StitchGeometryReceipt:
    request: StitchGeometryInput
    lexical_path: str
    resolved_path: str
    byte_count: int
    sha256: str
    pre_state: tuple[int, int, int, int, int, int]
    post_state: tuple[int, int, int, int, int, int]
    fingerprint: str = field(init=False)
    _content_input: InitVar[bytes] = b""
    _claim: InitVar[object] = None
    _content: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self, _content_input: bytes, _claim: object) -> None:
        if (
            _claim is not _GEOMETRY_FACTORY
            or type(self.request) is not StitchGeometryInput
            or type(self.lexical_path) is not str
            or type(self.resolved_path) is not str
            or type(self.byte_count) is not int
            or type(_content_input) is not bytes
            or self.byte_count != len(_content_input)
            or not 0 < self.byte_count <= _MAX_GEOMETRY_BYTES
            or type(self.pre_state) is not tuple
            or type(self.post_state) is not tuple
            or len(self.pre_state) != 6
            or self.pre_state != self.post_state
        ):
            raise TypeError("stitch geometry receipt is invalid")
        _sha256(self.sha256, "geometry digest")
        if hashlib.sha256(_content_input).hexdigest() != self.sha256:
            raise ValueError("geometry receipt content does not match its digest")
        fingerprint = module_plan_fingerprint(
            ModuleKind.STITCH,
            (
                "stitch-geometry-v1",
                self.request.kind,
                self.lexical_path,
                self.resolved_path,
                self.byte_count,
                self.sha256,
                self.pre_state,
                self.request.source_motors,
                self.request.reference_motor_positions,
                self.request.image_rotation,
                self.request.base_preset,
            ) + ((("image-flip", True),) if self.request.image_flip else ()),  # unmirrored: as before
        )
        object.__setattr__(self, "_content", bytes(_content_input))
        object.__setattr__(self, "fingerprint", fingerprint)

    @property
    def content(self) -> bytes:
        return bytes(self._content)

    def __copy__(self):
        raise TypeError("stitch geometry receipt is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("stitch geometry receipt is not copyable")

    def __reduce__(self):
        raise TypeError("stitch geometry receipt is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("stitch geometry receipt is not serializable")


def format_camera_mismatch(fitted: DetectorCamera, selected: DetectorCamera) -> str:
    calibration = mounting_description(fitted)
    chosen = mounting_description(selected)
    return (f"Calibration camera: {calibration}. Selected camera: {chosen}. "
            f"In Advanced ▸ Camera orientation, select {calibration}, or calibrate with this camera.")


def _require_fitted_camera(record, request):
    camera = None
    if "xdart_setup" in record:
        from xrd_tools.integrate.calibration_setup import parse_authored_setup
        try:
            camera = parse_authored_setup(record).camera
        except (KeyError, TypeError, ValueError) as error:
            raise StitchOperationRefused("CALIBRATION_SETUP_INVALID", str(error)) from error
    turned = record.get(TURNED_DETECTOR_KEY)
    if camera is None and turned is not None:
        camera = stitch_camera(ImageOrientation(rotation=turned["image_rotation"],
                                                flip_horizontal=turned["image_flip"]))
    if camera is None:
        return  # The legacy frame may only be known to the calibrated arm's operator.
    selected = ImageOrientation(rotation=request.image_rotation, flip_horizontal=request.image_flip)
    if stitch_orientation(camera) != selected:
        raise StitchOperationRefused(
            "GEOMETRY_CAMERA_MISMATCH", format_camera_mismatch(camera, stitch_camera(selected)),
        )


def capture_stitch_geometry(request: StitchGeometryInput) -> StitchGeometryReceipt:
    """Capture and validate one bounded, non-symlink geometry file."""

    if type(request) is not StitchGeometryInput:
        raise TypeError("geometry capture requires exact StitchGeometryInput")
    lexical = Path(request.path)
    try:
        lexical_state = os.lstat(lexical)
        if stat.S_ISLNK(lexical_state.st_mode):
            raise StitchOperationRefused(
                "GEOMETRY_SYMLINK_REFUSED", "geometry file cannot be a symlink"
            )
        resolved = lexical.resolve(strict=True)
        with builtins.open(resolved, "rb") as handle:
            pre = os.fstat(handle.fileno())
            if not stat.S_ISREG(pre.st_mode):
                raise StitchOperationRefused(
                    "GEOMETRY_UNAVAILABLE", "geometry asset is not a regular file"
                )
            raw = handle.read(_MAX_GEOMETRY_BYTES + 1)
            post = os.fstat(handle.fileno())
        current = os.stat(resolved, follow_symlinks=False)
    except StitchOperationRefused:
        raise
    except OSError as error:
        raise StitchOperationRefused(
            "GEOMETRY_UNAVAILABLE", "geometry asset is unavailable"
        ) from error
    pre_state, post_state = _file_state(pre), _file_state(post)
    if pre_state != post_state or post_state != _file_state(current):
        raise StitchOperationRefused(
            "GEOMETRY_REVISION_CHANGED", "geometry changed during capture"
        )
    if not raw:
        raise StitchOperationRefused("GEOMETRY_PARSE_FAILED", "geometry asset is empty")
    if len(raw) > _MAX_GEOMETRY_BYTES:
        raise StitchOperationRefused(
            "GEOMETRY_BYTE_LIMIT_EXCEEDED", "geometry asset exceeds 1 MiB"
        )
    digest = hashlib.sha256(raw).hexdigest()
    if request.expected_sha256 is not None and digest != request.expected_sha256:
        raise StitchOperationRefused(
            "GEOMETRY_HASH_MISMATCH", "geometry digest does not match expectation"
        )
    if request.kind is StitchGeometryKind.PYFAI_GONIOMETER_JSON:
        record = _json_mapping(raw)
        _require_fitted_camera(record, request)
        declared_positions = _json_position_names(record)
        bound_positions = tuple(name for name, _source in request.source_motors)
        if set(bound_positions) != set(declared_positions):
            raise StitchOperationRefused(
                "GEOMETRY_MOTOR_MAPPING_MISMATCH",
                "goniometer JSON source mapping must bind every declared "
                "position exactly once and no others (declared: "
                f"{', '.join(declared_positions)}; bound: "
                f"{', '.join(bound_positions) or 'none'})",
            )
        from xrd_tools.core.geometry.stacked_arm import STACKED_ARM_MARKERS

        constants = record["trans_function"].get("constants", {})
        if type(constants) is dict and any(marker in constants for marker in STACKED_ARM_MARKERS):
            from xrd_tools.core.geometry import Diffractometer

            try:
                Diffractometer.from_pyfai_goniometer(
                    record, source_motors=dict(request.source_motors)
                )
            except (KeyError, TypeError, ValueError, NotImplementedError) as error:
                raise StitchOperationRefused(
                    "GEOMETRY_PARSE_FAILED", "invalid stacked-arm calibration"
                ) from error
    else:
        try:
            from xrd_tools.integrate.calibration import load_detector_calibration

            load_detector_calibration(resolved, data=raw)
        except (ImportError, TypeError, ValueError) as error:
            raise StitchOperationRefused(
                "GEOMETRY_PARSE_FAILED", "PONI geometry is not one strict configured record"
            ) from error
    return StitchGeometryReceipt(
        request,
        str(lexical),
        str(resolved),
        len(raw),
        digest,
        pre_state,
        post_state,
        _content_input=raw,
        _claim=_GEOMETRY_FACTORY,
    )


def _revalidate_geometry(receipt: StitchGeometryReceipt) -> bytes:
    current = capture_stitch_geometry(receipt.request)
    fields = (
        "lexical_path",
        "resolved_path",
        "byte_count",
        "sha256",
        "pre_state",
        "post_state",
        "fingerprint",
    )
    if any(getattr(current, name) != getattr(receipt, name) for name in fields):
        raise StitchOperationRefused(
            "GEOMETRY_IDENTITY_MISMATCH", "geometry no longer matches its receipt"
        )
    return current.content


def _relative_locator(
    path: str | Path,
    project_root: Path,
    name: str,
    *,
    must_exist: bool = True,
) -> str:
    try:
        resolved = Path(path).expanduser().resolve(strict=must_exist)
        relative = resolved.relative_to(project_root)
    except (OSError, ValueError) as error:
        raise StitchOperationRefused(
            "INPUT_OUTSIDE_PROJECT",
            f"{name} must resolve inside the selected Project root",
        ) from error
    value = relative.as_posix()
    if not value or value == "." or len(value.encode("utf-8")) > 4096:
        raise StitchOperationRefused(
            "INPUT_LOCATOR_INVALID", f"{name} has no bounded Project-relative locator"
        )
    return value


def _portable_json_value(value: object, *, depth: int = 0) -> object:
    if depth > _MAX_JSON_DEPTH:
        raise StitchOperationRefused(
            "SOURCE_SPEC_INVALID", "source options exceed the nesting bound"
        )
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if type(key) is not str or not key or len(key) > 4096:
                raise StitchOperationRefused(
                    "SOURCE_SPEC_INVALID", "source option key is invalid"
                )
            result[key] = _portable_json_value(item, depth=depth + 1)
        return result
    if type(value) in {tuple, list}:
        return [_portable_json_value(item, depth=depth + 1) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _portable_json_value(value.value, depth=depth + 1)
    if isinstance(value, np.generic):
        return _portable_json_value(value.item(), depth=depth + 1)
    if type(value) in {str, bool, int} or value is None:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise StitchOperationRefused(
        "SOURCE_SPEC_INVALID", "source options contain an unsupported value"
    )


def _revision(value: object, name: str) -> tuple[int, int, int, int, int, int]:
    if (
        type(value) is not tuple
        or len(value) != 6
        or any(type(item) is not int for item in value)
    ):
        raise TypeError(f"{name} must be one exact file revision")
    return value


def _manifest_relative_path(value: object, name: str) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > 4096:
        raise TypeError(f"{name} must be a bounded relative path")
    path = Path(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{name} must be a normalized relative path")
    return path.as_posix()


@dataclass(frozen=True, slots=True)
class StitchManifestFile:
    relative_path: str
    revision: tuple[int, int, int, int, int, int] | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "relative_path",
            _manifest_relative_path(self.relative_path, "manifest file path"),
        )
        if self.revision is not None:
            _revision(self.revision, "manifest file revision")


@dataclass(frozen=True, slots=True)
class StitchContribution:
    label: int
    file_ordinal: int
    source_frame_index: int
    values: tuple[tuple[str, int, float], ...]
    constituents: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.label) is not int
            or type(self.file_ordinal) is not int
            or self.file_ordinal < 0
            or type(self.source_frame_index) is not int
            or self.source_frame_index < 0
            or type(self.values) is not tuple
        ):
            raise TypeError("Stitch contribution is invalid")
        parsed: list[tuple[str, int, float]] = []
        for item in self.values:
            if (
                type(item) is not tuple
                or len(item) != 3
                or type(item[0]) is not str
                or not item[0]
                or type(item[1]) is not int
                or item[1] < 0
                or type(item[2]) is not float
                or not math.isfinite(item[2])
            ):
                raise TypeError("Stitch contribution metadata value is invalid")
            parsed.append(item)
        if tuple(parsed) != tuple(sorted(parsed, key=lambda item: (item[0], item[1]))):
            raise ValueError("Stitch contribution metadata values must be sorted")
        if len({(name, occurrence) for name, occurrence, _value in parsed}) != len(parsed):
            raise ValueError("Stitch contribution metadata values must be unique")
        if type(self.constituents) is not tuple or any(type(item) is not tuple or len(item) != 2
            or any(type(value) is not int or value < 0 for value in item) for item in self.constituents):
            raise TypeError("Stitch constituent locators are invalid")


@dataclass(eq=False, frozen=True, slots=True)
class StitchInputManifestReceipt:
    project_root: str
    source_relative_path: str
    source_kind: str
    source_entry: str | None
    source_scan: str | None
    source_spec_digest: str
    source_options_json: str = field(repr=False)
    primary_revision: tuple[int, int, int, int, int, int]
    files: tuple[StitchManifestFile, ...]
    contributions: tuple[StitchContribution, ...]
    source_fingerprint: str
    module_source_fingerprint: str
    fingerprint: str = field(init=False)
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        try:
            root = Path(self.project_root)
            options = json.loads(self.source_options_json)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise TypeError("Stitch input manifest is invalid") from error
        if (
            _claim is not _REQUEST_FACTORY
            or type(self.project_root) is not str
            or not root.is_absolute()
            or type(self.source_kind) is not str
            or not self.source_kind
            or (self.source_entry is not None and type(self.source_entry) is not str)
            or (self.source_scan is not None and type(self.source_scan) is not str)
            or type(options) is not dict
            or type(self.files) is not tuple
            or not self.files
            or len(self.files) > _MAX_MANIFEST_FILES
            or any(type(item) is not StitchManifestFile for item in self.files)
            or len({item.relative_path for item in self.files}) != len(self.files)
            or type(self.contributions) is not tuple
            or not self.contributions
            or len(self.contributions) > _MAX_CONTRIBUTIONS
            or any(type(item) is not StitchContribution for item in self.contributions)
            or any(item.file_ordinal >= len(self.files) for item in self.contributions)
            or any(ordinal >= len(self.files) for item in self.contributions for ordinal, _index in item.constituents)
            or len({item.label for item in self.contributions})
            != len(self.contributions)
        ):
            raise TypeError("Stitch input manifest is invalid")
        canonical_options = json.dumps(
            options,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        if canonical_options != self.source_options_json:
            raise ValueError("Stitch input manifest source options are not canonical")
        object.__setattr__(
            self,
            "source_relative_path",
            _manifest_relative_path(self.source_relative_path, "source path"),
        )
        _revision(self.primary_revision, "source primary revision")
        _sha256(self.source_spec_digest, "source spec digest")
        _sha256(self.source_fingerprint, "source fingerprint")
        _sha256(self.module_source_fingerprint, "module source fingerprint")
        object.__setattr__(
            self,
            "fingerprint",
            module_plan_fingerprint(ModuleKind.STITCH, self._canonical_value()),
        )
        encoded = json.dumps(
            self.to_provenance(),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        if len(encoded) > _MAX_MANIFEST_BYTES:
            raise StitchOperationRefused(
                "MANIFEST_BYTE_LIMIT_EXCEEDED",
                "Stitch persisted input manifest exceeds 512 KiB",
            )

    def _canonical_value(self) -> tuple[object, ...]:
        return (
            "stitch-input-manifest-v1",
            self.source_relative_path,
            self.source_kind,
            self.source_entry,
            self.source_scan,
            self.source_spec_digest,
            json.loads(self.source_options_json),
            self.primary_revision,
            tuple((item.relative_path, item.revision) for item in self.files),
            tuple(
                (
                    item.label,
                    item.file_ordinal,
                    item.source_frame_index,
                    item.values,
                    *((item.constituents,) if item.constituents else ()),
                )
                for item in self.contributions
            ),
            self.source_fingerprint,
            self.module_source_fingerprint,
        )

    def to_provenance(self) -> dict[str, object]:
        return {
            "schema_version": "stitch-input-manifest-v1",
            "source": {
                "relative_path": self.source_relative_path,
                "kind": self.source_kind,
                "entry": self.source_entry,
                "scan": self.source_scan,
                "source_spec_digest": self.source_spec_digest,
                "options": json.loads(self.source_options_json),
                "primary_revision": list(self.primary_revision),
                "source_fingerprint": self.source_fingerprint,
                "module_source_fingerprint": self.module_source_fingerprint,
            },
            "files": [
                {
                    "relative_path": item.relative_path,
                    "revision": (
                        None if item.revision is None else list(item.revision)
                    ),
                }
                for item in self.files
            ],
            "contributions": [
                {
                    "label": item.label,
                    "file_ordinal": item.file_ordinal,
                    "source_frame_index": item.source_frame_index,
                    "values": [
                        {"name": name, "occurrence": occurrence, "value": value}
                        for name, occurrence, value in item.values
                    ],
                    **({"constituents": [{"file_ordinal": ordinal, "source_frame_index": index}
                        for ordinal, index in item.constituents]} if item.constituents else {}),
                }
                for item in self.contributions
            ],
            "fingerprint": self.fingerprint,
        }

    def __copy__(self):
        raise TypeError("Stitch input manifest is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("Stitch input manifest is not copyable")

    def __reduce__(self):
        raise TypeError("Stitch input manifest is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("Stitch input manifest is not serializable")


@dataclass(eq=False, frozen=True, slots=True)
class StitchGroupManifestReceipt:
    """Ordered per-source manifests with one explicit global frame map."""

    members: tuple[StitchInputManifestReceipt, ...]
    module_source_fingerprint: str
    files: tuple[StitchManifestFile, ...] = field(init=False)
    contributions: tuple[StitchContribution, ...] = field(init=False)
    member_frames: tuple[tuple[int, int], ...] = field(init=False)
    fingerprint: str = field(init=False)
    _claim: InitVar[object] = None
    #: NEXT-1219-SPEC-OCCURRENCE: the relative paths of SPEC files that are the primary of members each bound by
    #: its own scan occurrence; a member admitted before a later scan was written and one admitted after it record
    #: that shared file's revision differently, and the group keeps the first member's row
    _occurrence_primaries: InitVar[frozenset] = frozenset()

    def __post_init__(self, _claim, _occurrence_primaries):
        if (_claim is not _REQUEST_FACTORY or type(self.members) is not tuple
                or not self.members or any(type(m) is not StitchInputManifestReceipt for m in self.members)
                or len({m.project_root for m in self.members}) != 1):
            raise TypeError("invalid Stitch group manifest")
        _sha256(self.module_source_fingerprint, "group source fingerprint")
        files, contributions, member_frames = [], [], []
        by_path = {}

        def occurrence_primary(member, item):
            return (member.source_kind == SourceKind.SPEC.value and item.relative_path == member.source_relative_path
                    and item.relative_path in _occurrence_primaries)
        primary_rows = set()  # rows recorded as an occurrence-bound SPEC primary of their first member
        for index, member in enumerate(self.members):
            for item in member.files:
                if item.relative_path not in by_path:
                    by_path[item.relative_path] = len(files)
                    files.append(item)
                    if occurrence_primary(member, item):
                        primary_rows.add(item.relative_path)
                elif files[by_path[item.relative_path]] != item and not (
                        item.relative_path in primary_rows and occurrence_primary(member, item)):
                    raise StitchOperationRefused("SOURCE_IDENTITY_MISMATCH")
            for item in member.contributions:
                contributions.append(replace(item, label=len(contributions), file_ordinal=
                    by_path[member.files[item.file_ordinal].relative_path]))
                member_frames.append((index, item.label))
        if len(contributions) > _MAX_CONTRIBUTIONS or len(files) > _MAX_MANIFEST_FILES:
            raise StitchOperationRefused("MANIFEST_CONTRIBUTION_LIMIT_EXCEEDED")
        object.__setattr__(self, "files", tuple(files))
        object.__setattr__(self, "contributions", tuple(contributions))
        object.__setattr__(self, "member_frames", tuple(member_frames))
        object.__setattr__(self, "fingerprint", module_plan_fingerprint(ModuleKind.STITCH,
            ("stitch-group-manifest-v1", self.module_source_fingerprint, tuple(m.fingerprint for m in self.members))))
        if len(json.dumps(self.to_provenance()).encode()) > _MAX_MANIFEST_BYTES:
            raise StitchOperationRefused("MANIFEST_BYTE_LIMIT_EXCEEDED")

    @property
    def project_root(self): return self.members[0].project_root
    @property
    def source_relative_path(self): return self.members[0].source_relative_path
    @property
    def source_scan(self): return None

    def to_provenance(self):
        return {"schema_version": "stitch-group-manifest-v1",
                "members": [member.to_provenance() for member in self.members],
                "member_frames": [list(value) for value in self.member_frames],
                "fingerprint": self.fingerprint}


def _source_members(source):
    return source.members if type(source) is ModuleSourceGroupReceipt else (source,)


def _table_names(table):
    if type(table) is tuple:
        names = tuple(column.name for column in table[0].columns)
        # Every selected motor must have the same unambiguous availability.
        return names
    return tuple(column.name for column in table.columns)


def _project_source_options(analysis, root: Path) -> str:
    """Return the closed, Project-relative S1 source-policy projection."""

    if analysis.source_spec.metadata_uri is not None:
        raise StitchOperationRefused(
            "SOURCE_SPEC_UNSUPPORTED",
            "S1 Stitch does not accept the unused SourceSpec.metadata_uri field",
        )
    options = dict(analysis.source_spec.options)
    if analysis.resolved_kind is SourceKind.SPEC:
        allowed = {"scan", "image_dir", "image_stem", "read_image_kwargs", "require_complete_images", "point_images", "nexus_entry"}
        if (
            analysis.resolved_entry is not None
            or not analysis.resolved_scan
            or options.get("scan") != analysis.resolved_scan
            or not options.get("image_dir")
        ):
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 SPEC Stitch requires one resolved scan and image directory",
            )
        unexpected = set(options) - allowed
        if unexpected:
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                f"S1 SPEC source has unsupported options {sorted(unexpected)}",
            )
        projected = dict(options)
        projected["image_dir"] = _relative_locator(
            options["image_dir"], root, "SPEC image directory"
        )
        read_options = options.get("read_image_kwargs", {})
        if type(read_options) is not dict:
            read_options = dict(read_options)
        allowed_read = {
            "detector_shape",
            "detector",
            "raw_dtype",
            "raw_header_skip",
            "threshold",
            "rotation",
        }
        unexpected_read = set(read_options) - allowed_read
        if unexpected_read:
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 SPEC image reader has unsupported options "
                f"{sorted(unexpected_read)}",
            )
        projected["read_image_kwargs"] = read_options
    elif analysis.resolved_kind is SourceKind.TIFF_SERIES:
        allowed = {
            "selected_file",
            "files",
            "pattern",
            "scan_name",
            "metadata_format",
            "selection_mode",
            "meta_dir",
            "detector_shape",
            "detector",
            "raw_dtype",
            "raw_header_skip",
            "admitted_motor_values",
        }
        if analysis.resolved_entry is not None or analysis.resolved_scan is not None:
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 TIFF Stitch does not accept container entry or scan fields",
            )
        unexpected = set(options) - allowed
        if unexpected:
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                f"S1 TIFF source has unsupported options {sorted(unexpected)}",
            )
        projected = dict(options)
        selected = options.get("selected_file")
        files = options.get("files")
        if type(selected) is not str or not selected or type(files) is not tuple or not files:
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 TIFF Stitch requires one frozen selected file and member tuple",
            )
        if any(type(item) is not str or not item for item in files):
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 TIFF Stitch members must be exact nonempty path strings",
            )
        try:
            source_root = Path(analysis.resolved_root).resolve(strict=True)
            selected_resolved = Path(selected).expanduser().resolve(strict=True)
            members_resolved = tuple(
                Path(item).expanduser().resolve(strict=True) for item in files
            )
        except OSError as error:
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 TIFF Stitch source intent is no longer available",
            ) from error
        selection_mode = options.get("selection_mode")
        if (
            not source_root.is_dir()
            or selected_resolved.parent != source_root
            or any(member.parent != source_root for member in members_resolved)
            or sum(member == selected_resolved for member in members_resolved) != 1
            or len(set(members_resolved)) != len(members_resolved)
            or selection_mode not in {None, "single_image"}
            or (selection_mode == "single_image" and len(members_resolved) != 1)
        ):
            raise StitchOperationRefused(
                "SOURCE_SPEC_UNSUPPORTED",
                "S1 TIFF Stitch requires one coherent selected member, series root, "
                "and single-image marker",
            )
        projected["selected_file"] = _relative_locator(
            selected_resolved, root, "TIFF selected file"
        )
        projected["files"] = tuple(
            _relative_locator(item, root, "TIFF member")
            for item in members_resolved
        )
        if options.get("meta_dir") not in {None, ""}:
            projected["meta_dir"] = _relative_locator(
                options["meta_dir"], root, "TIFF metadata directory"
            )
        admitted = options.get("admitted_motor_values")
        if admitted is not None:
            if type(admitted) is not tuple:
                raise StitchOperationRefused(
                    "SOURCE_SPEC_UNSUPPORTED",
                    "TIFF admitted motor values must be one frozen tuple",
                )
            projected_rows: list[tuple[str, str, float]] = []
            for item in admitted:
                if (
                    type(item) is not tuple
                    or len(item) != 3
                    or type(item[1]) is not str
                    or not item[1]
                    or type(item[2]) is not float
                    or not math.isfinite(item[2])
                ):
                    raise StitchOperationRefused(
                        "SOURCE_SPEC_UNSUPPORTED",
                        "TIFF admitted motor value is invalid",
                    )
                projected_rows.append(
                    (
                        _relative_locator(
                            item[0], root, "TIFF admitted motor member"
                        ),
                        item[1],
                        item[2],
                    )
                )
            projected["admitted_motor_values"] = tuple(projected_rows)
    elif analysis.resolved_kind in {SourceKind.NEXUS_STACK, SourceKind.EIGER_MASTER}:
        if set(options) - {"point_images", "scan_point_count", "scan_point_count_path"} or not analysis.resolved_entry:
            raise StitchOperationRefused("SOURCE_SPEC_UNSUPPORTED", "NeXus requires an exact entry and no reader overrides")
        projected = options
    else:
        raise StitchOperationRefused("SOURCE_KIND_UNSUPPORTED")

    portable = _portable_json_value(projected)
    return json.dumps(
        portable,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _manifest_numeric_lookup(
    table,
    selectors: tuple[MetadataColumnSelector, ...],
) -> tuple[dict[int, int], tuple[tuple[MetadataColumnSelector, np.ndarray], ...]]:
    positions: dict[int, int] = {}
    for index, label in enumerate(table.labels):
        if type(label) is not int or label in positions:
            raise StitchOperationRefused(
                "SOURCE_IDENTITY_MISMATCH", "metadata labels are not exact and unique"
            )
        positions[label] = index
    columns: dict[str, list[object]] = {}
    for column in table.columns:
        columns.setdefault(column.name, []).append(column)
    selected: list[tuple[MetadataColumnSelector, np.ndarray]] = []
    for selector in selectors:
        matches = columns.get(selector.name, ())
        if (
            selector.occurrence >= len(matches)
            or matches[selector.occurrence].numeric is None
        ):
            raise StitchOperationRefused(
                "INVALID_METADATA_SELECTOR",
                f"metadata column {selector.name!r} is not a numeric input",
            )
        values = matches[selector.occurrence].numeric
        if values.shape != (len(positions),):
            raise StitchOperationRefused(
                "SOURCE_IDENTITY_MISMATCH", "metadata column length changed"
            )
        selected.append((selector, values))
    return positions, tuple(selected)


def _capture_input_manifest(
    source: ModuleSourceReceipt,
    table,
    project_root: str | Path,
    selectors: tuple[MetadataColumnSelector, ...],
    member_selectors: tuple[tuple[MetadataColumnSelector, ...], ...] | None = None,
) -> StitchInputManifestReceipt:
    """``member_selectors``: a group's columns member by member (NORMALIZATION-TRANSM-1229: a member recording its
    transmission reads it in place of its foil column); None, ``selectors`` for every member."""
    if type(source) is ModuleSourceGroupReceipt:
        manifests = tuple(
            _capture_input_manifest(member, member_table, project_root,
                                    selectors if member_selectors is None else member_selectors[index])
            for index, (member, member_table) in enumerate(zip(source.members, table, strict=True))
        )
        proven = {}  # SPEC primary path -> whether every member reading it is bound by its occurrence
        for member, manifest in zip(source.members, manifests, strict=True):
            if manifest.source_kind == SourceKind.SPEC.value:
                path = manifest.source_relative_path
                proven[path] = proven.get(path, True) and member.analysis.spec_occurrence is not None
        return StitchGroupManifestReceipt(manifests, source.fingerprint, _REQUEST_FACTORY,
                                          frozenset(path for path, ok in proven.items() if ok))
    try:
        root = Path(project_root).expanduser().resolve(strict=True)
    except (OSError, TypeError) as error:
        raise StitchOperationRefused(
            "PROJECT_UNAVAILABLE", "selected Project root is unavailable"
        ) from error
    if not root.is_dir():
        raise StitchOperationRefused(
            "PROJECT_UNAVAILABLE", "selected Project root is not a directory"
        )
    analysis = source.analysis
    source_relative = _relative_locator(analysis.resolved_root, root, "source")
    source_options_json = _project_source_options(analysis, root)
    if analysis.primary_post_state is None:
        raise StitchOperationRefused(
            "SOURCE_IDENTITY_MISMATCH", "source has no exact primary revision"
        )
    dependency_rows = (
        (
            analysis.lexical_root,
            analysis.resolved_root,
            analysis.primary_post_state,
        ),
        *analysis.dependency_revisions,
    )
    files: list[StitchManifestFile] = []
    file_ordinals: dict[Path, int] = {}
    dependency_by_resolved: dict[
        Path, tuple[int, int, int, int, int, int] | None
    ] = {}
    contributions: list[StitchContribution] = []
    charge = len(source_options_json.encode("utf-8")) + 1024

    def charge_piece(value: object) -> None:
        nonlocal charge
        charge += len(
            json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        ) + 1
        if charge > _MAX_MANIFEST_BYTES:
            raise StitchOperationRefused(
                "MANIFEST_BYTE_LIMIT_EXCEEDED",
                "Stitch input manifest exceeds 512 KiB while being captured",
            )

    for _lexical, raw_resolved, revision in dependency_rows:
        resolved = Path(raw_resolved)
        previous = dependency_by_resolved.get(resolved, ...)
        if previous is not ...:
            if previous != revision:
                raise StitchOperationRefused(
                    "SOURCE_IDENTITY_MISMATCH",
                    "source dependency revisions disagree",
                )
            continue
        if len(files) >= _MAX_MANIFEST_FILES:
            raise StitchOperationRefused(
                "MANIFEST_FILE_LIMIT_EXCEEDED",
                "Stitch input manifest exceeds 8192 dependency files",
            )
        relative = _relative_locator(
            resolved,
            root,
            "source dependency",
            must_exist=revision is not None,
        )
        item = StitchManifestFile(relative, revision)
        ordinal = len(files)
        files.append(item)
        file_ordinals[resolved] = ordinal
        dependency_by_resolved[resolved] = revision
        charge_piece(
            {
                "relative_path": item.relative_path,
                "revision": None if revision is None else list(revision),
            }
        )

    label_positions, selected_columns = _manifest_numeric_lookup(table, selectors)
    try:
        with requalified_analysis_source(analysis) as opened:
            for label in source.selected_labels:
                if len(contributions) >= _MAX_CONTRIBUTIONS:
                    raise StitchOperationRefused(
                        "MANIFEST_CONTRIBUTION_LIMIT_EXCEEDED",
                        "Stitch selection exceeds 4096 contributions",
                    )
                frame = opened.frame_for(label)
                if frame.source_path is None or type(frame.source_frame_index) is not int:
                    raise StitchOperationRefused(
                        "RAW_LOCATOR_MISSING",
                        f"selected frame {label} has no exact raw source locator",
                    )
                try:
                    resolved = Path(frame.source_path).expanduser().resolve(strict=True)
                    state = _file_state(os.stat(resolved, follow_symlinks=False))
                except OSError as error:
                    raise StitchOperationRefused(
                        "RAW_SOURCE_UNAVAILABLE",
                        f"selected frame {label} raw source is unavailable",
                    ) from error
                if not stat.S_ISREG(state[0]) or dependency_by_resolved.get(resolved) != state:
                    raise StitchOperationRefused(
                        "SOURCE_IDENTITY_MISMATCH",
                        f"selected frame {label} raw source is outside its receipt",
                    )
                try:
                    ordinal = file_ordinals[resolved]
                    position = label_positions[label]
                except KeyError as error:
                    raise StitchOperationRefused(
                        "SOURCE_IDENTITY_MISMATCH",
                        "selected raw source or label is outside its receipt",
                    ) from error
                values_list: list[tuple[str, int, float]] = []
                for selector, column in selected_columns:
                    value = float(column[position])
                    if not math.isfinite(value):
                        raise StitchOperationRefused(
                            "INVALID_METADATA_VALUE",
                            f"metadata column {selector.name!r} contains a non-finite value",
                        )
                    values_list.append(
                        (selector.name, selector.occurrence, value)
                    )
                constituents = ()
                if frame.point_statistics_loader is not None:
                    locators = opened.point_raw_locators(label)
                    constituents = tuple((file_ordinals[Path(path).expanduser().resolve(strict=True)], index)
                                         for path, index in locators)
                contribution = StitchContribution(
                    label,
                    ordinal,
                    frame.source_frame_index,
                    tuple(sorted(values_list)),
                    constituents,
                )
                charge_piece(
                    {
                        "label": contribution.label,
                        "file_ordinal": contribution.file_ordinal,
                        "source_frame_index": contribution.source_frame_index,
                        "values": contribution.values,
                        **({"constituents": contribution.constituents} if contribution.constituents else {}),
                    }
                )
                contributions.append(contribution)
    except AnalysisSourceLeaseRefused as error:
        raise StitchOperationRefused(error.code) from error
    return StitchInputManifestReceipt(
        str(root),
        source_relative,
        analysis.resolved_kind.value,
        analysis.resolved_entry,
        analysis.resolved_scan,
        analysis.source_spec_digest,
        source_options_json,
        analysis.primary_post_state,
        tuple(files),
        tuple(contributions),
        analysis.source_fingerprint,
        source.fingerprint,
        _REQUEST_FACTORY,
    )


@dataclass(frozen=True, slots=True)
class StitchFoilNormalization:
    """Decision 4's foil choices (maintainer, 2026-10-01: "There are monitors both before and after the foil. So
    add the 4th choice"): each frame divided by its foils' transmission, with its exposure when the plan has no
    monitor (Foil transmission × exposure), or with a monitor before the foils (Monitor × foil transmission; a
    monitor after the foils already includes their attenuation, and is the plan's monitor alone). The divisor is
    the shared ``xrd_tools.corrections.normalization.frame_divisors``, RSM's too.

    ``transmission_selector`` (NORMALIZATION-TRANSM-1229): the column in which a scan records its transmission
    (``transm``). A scan that records it is divided by it in place of its foil codes, and never reads its foil column;
    the others keep their codes. None is the rule before 1.2.29, every scan's foil codes, and keeps every identity."""

    foil_selector: MetadataColumnSelector
    absorption_lengths: tuple[float, float, float, float]
    exposure_selector: MetadataColumnSelector | None = None
    transmission_selector: MetadataColumnSelector | None = None

    def __post_init__(self) -> None:
        if type(self.foil_selector) is not MetadataColumnSelector or any(
                selector is not None and type(selector) is not MetadataColumnSelector
                for selector in (self.exposure_selector, self.transmission_selector)):
            raise TypeError("a foil correction's columns must be exact MetadataColumnSelectors")
        if type(self.absorption_lengths) is not tuple or len(self.absorption_lengths) != 4:
            raise TypeError("foil absorption lengths must be an exact four-tuple")
        lengths = tuple(float(value) for value in self.absorption_lengths)
        if not all(math.isfinite(value) and value >= 0 for value in lengths) or not any(lengths):
            raise ValueError("foil absorption lengths must be finite, non-negative and not all zero")
        if self.exposure_selector == self.foil_selector:
            raise ValueError("the foil and exposure columns must be distinct")
        if self.transmission_selector is not None:
            if self.transmission_selector in (self.foil_selector, self.exposure_selector):
                raise ValueError("the transmission column must be distinct from the foil and exposure columns")
            if self.transmission_selector.occurrence != 0:
                raise ValueError("the transmission column is read at its first occurrence")
        object.__setattr__(self, "absorption_lengths", lengths)

    def mode(self) -> str:
        return "monitor-foil-transmission" if self.exposure_selector is None else "foil-transmission-exposure"


@dataclass(frozen=True, slots=True)
class StitchOperationPlan:
    geometry: StitchGeometryReceipt
    backend: str = "multigeometry"
    mode: str = "1d"
    npt_1d: int = 1500
    npt_rad_2d: int = 1000
    npt_azim_2d: int = 360
    radial_range: tuple[float, float] | None = None
    azimuth_range: tuple[float, float] | None = None
    unit: str = "q_A^-1"
    method: str = "full"
    monitor_selector: MetadataColumnSelector | None = None
    use_detector_mask: bool = True
    max_frame_bytes: int = 256 * 1024 * 1024
    native_records: bool = False
    conditioning: StitchConditioning | None = None
    mask_path: str | Path | None = None
    frame_screen: FrameScreenPolicy = field(default_factory=FrameScreenPolicy)
    #: 'calibrated' keeps a stacked arm's fitted sample offset; 'rotation_axis'
    #: drops it for a sample centred on the rotation axis (e.g. after GI alignment).
    sample_position: str = "calibrated"
    #: pyFAI corrections. Solid angle stays on for a stacked arm with a sample
    #: offset, whose per-frame distances differ. polarization_factor None = off.
    correct_solid_angle: bool = True
    polarization_factor: float | None = 0.99
    error_model: str | None = None
    dark_path: str | Path | None = None
    flat_path: str | Path | None = None
    #: Flat pixels below this fraction of the flat's median are masked as dead.
    flat_min_fraction: float = DEFAULT_MIN_FLAT_FRACTION
    #: Grazing incidence: GI cuts written beside I(q), and a Stitch 2D's q_ip-q_oop map (native, in Q).
    gi: StitchGI | None = None
    #: A native Stitch 2D's map axis, as Int 2D's: its radial unit and range (None: its frames' extent);
    #: ``unit`` and ``radial_range`` are I(q)'s beside it.
    map_unit: str = "q_A^-1"
    map_radial_range: tuple[float, float] | None = None
    #: A native Stitch's I(q) χ window (°), as Int 1D's azimuthal range (a Stitch 2D's I(q) beside the
    #: map too); None: every χ. ``azimuth_range`` is the map's.
    azimuth_range_1d: tuple[float, float] | None = None
    #: Decision 4's foil choices (``StitchFoilNormalization``); None: the monitor alone, or none.
    foil_normalization: StitchFoilNormalization | None = None
    #: Frozen base acquisition energy from admitted metadata; the fitted offset stays separate.
    metadata_energy_eV: float | None = None
    #: The effective user mask must match the admitted setup or captured recipe bytes.
    expected_mask_sha256: str | None = None
    #: HOT-PIXEL-MASK-1229: each scan's hot pixels (this cutoff) and dead pixels are masked, found once from its first
    #: ``unchanged_frames`` frames (native records; ``bad_pixels``); None and False: neither
    hot_pixel_cutoff: float | None = None
    dead_pixels: bool = False
    unchanged_frames: int = DEFAULT_UNCHANGED_FRAMES

    @property
    def bad_pixels(self) -> BadPixelPolicy:
        return BadPixelPolicy(self.hot_pixel_cutoff, self.dead_pixels, self.unchanged_frames)
    _mask_receipt: object = field(init=False, default=None, repr=False)
    _dark_receipt: object = field(init=False, default=None, repr=False)
    _flat_receipt: object = field(init=False, default=None, repr=False)
    #: the detector's own mask the dark and flat checks left out (``native_detector_mask``); not identity
    _detector_mask: object = field(init=False, default=None, repr=False, compare=False)
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.geometry) is not StitchGeometryReceipt:
            raise TypeError("stitch plan requires an exact geometry receipt")
        if self.metadata_energy_eV is not None and (
            not self.native_records or isinstance(self.metadata_energy_eV, bool)
            or not isinstance(self.metadata_energy_eV, (int, float))
            or not math.isfinite(self.metadata_energy_eV) or self.metadata_energy_eV <= 0
        ):
            raise ValueError('native metadata energy must be finite and positive')
        if self.backend != "multigeometry":
            raise ValueError("S1 supports only the multigeometry backend")
        if self.mode not in {"1d", "2d"}:
            raise ValueError("stitch mode must be '1d' or '2d'")
        for name in ("npt_1d", "npt_rad_2d", "npt_azim_2d"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= _MAX_AXIS_POINTS:
                raise ValueError(f"{name} must be a bounded positive exact integer")
        if self.npt_rad_2d * self.npt_azim_2d > _MAX_2D_POINTS:
            raise ValueError("2-D Stitch output exceeds the bounded artifact point limit")
        if self.mode == "2d" and not self.native_records:  # the old Stitch 2D layout was removed
            raise ValueError("a Stitch 2D is a native record")
        _native_plan_fields(self)
        radial = _range(self.radial_range, "radial range", required=not self.native_records)
        # a map's None: its frames' own χ extent, scouted as the radial one is
        azimuth = _range(self.azimuth_range, "azimuth range", required=False)

        if self.mode == "1d" and azimuth is not None:
            raise ValueError("a 1-D Stitch plan cannot carry an azimuth range")
        if self.unit not in ({"q_A^-1", "2th_deg"} if self.native_records else {"q_A^-1"}) or self.method != "full":
            raise ValueError("S1 requires unit='q_A^-1' and notebook method='full'")
        if (
            self.monitor_selector is not None
            and type(self.monitor_selector) is not MetadataColumnSelector
        ):
            raise TypeError("monitor selector must be exact MetadataColumnSelector")
        if type(self.use_detector_mask) is not bool:
            raise TypeError("use_detector_mask must be an exact bool")
        if type(self.frame_screen) is not FrameScreenPolicy:
            raise TypeError("frame screen must be an exact FrameScreenPolicy")
        if self.sample_position not in SAMPLE_POSITIONS:
            raise ValueError(f"sample position must be one of {SAMPLE_POSITIONS}")
        if (
            type(self.max_frame_bytes) is not int
            or not 1 <= self.max_frame_bytes <= 4 * 1024 * 1024 * 1024
        ):
            raise ValueError("max_frame_bytes must be a bounded positive exact integer")
        _correction_fields(self)
        _gi_field(self)
        _map_axis_fields(self)
        _chi_window_field(self)
        _foil_normalization_field(self)
        object.__setattr__(self, "radial_range", radial)
        object.__setattr__(self, "azimuth_range", azimuth)
        object.__setattr__(
            self,
            "fingerprint",
            module_plan_fingerprint(ModuleKind.STITCH, self._canonical_value()),
        )

    def _canonical_value(self) -> tuple[object, ...]:
        selector = self.monitor_selector
        value = (
            "stitch-operation-plan-v1",
            self.geometry.fingerprint,
            self.backend,
            self.mode,
            self.npt_1d,
            self.npt_rad_2d,
            self.npt_azim_2d,
            self.radial_range,
            self.azimuth_range,
            self.unit,
            self.method,
            None if selector is None else (selector.name, selector.occurrence),
            self.use_detector_mask,
            "streaming-multigeometry-v1",
            self.max_frame_bytes,
            self.frame_screen.identity(),
            ("sample-position", self.sample_position),
            ("corrections-v1", self.correct_solid_angle, self.polarization_factor,
             self.error_model,
             None if self._dark_receipt is None else self._dark_receipt.fingerprint,
             None if self._flat_receipt is None else self._flat_receipt.fingerprint),
        ) + _flat_cutoff_identity(self) + _gi_identity(self) + _map_axis_identity(self) + _chi_window_identity(self) \
            + _foil_normalization_identity(self)
        return value + native_plan_identity(self) if self.native_records else value


@dataclass(frozen=True, slots=True)
class XuStitchOperationPlan:
    calibration: XuStitchCalibrationReceipt
    effective_geometry: XuStitchEffectiveGeometryProjection
    q_min_A_inverse: float | None = None
    q_max_A_inverse: float | None = None
    npt_1d: int = 1500
    monitor_selector: MetadataColumnSelector | None = None
    max_frame_bytes: int = 256 * 1024 * 1024
    unit: str = "q_A^-1"
    radial_range: tuple[float, float] | None = None
    native_records: bool = False
    conditioning: StitchConditioning | None = None
    mask_path: str | Path | None = None
    frame_screen: FrameScreenPolicy = field(default_factory=FrameScreenPolicy)
    #: pyFAI's polarization, dark and flat, applied like MultiGeometry; None = off.
    polarization_factor: float | None = 0.99
    dark_path: str | Path | None = None
    flat_path: str | Path | None = None
    flat_min_fraction: float = DEFAULT_MIN_FLAT_FRACTION
    #: Grazing incidence: a GI cut written beside I(q) (native Stitch 1D only).
    gi: StitchGI | None = None
    #: '2d' (native records): the (radial, χ) map beside I(q), its points and χ range (°).
    mode: str = "1d"
    npt_rad_2d: int = 1000
    npt_azim_2d: int = 360
    azimuth_range: tuple[float, float] | None = None
    #: The map's radial unit and range (None: its frames' extent), as Int 2D's; I(q)'s are ``unit``, ``radial_range``.
    map_unit: str = "q_A^-1"
    map_radial_range: tuple[float, float] | None = None
    #: I(q)'s χ window (°; native records), as ``StitchOperationPlan``'s; None: every χ.
    azimuth_range_1d: tuple[float, float] | None = None
    #: Decision 4's foil choices (``StitchFoilNormalization``); None: the monitor alone, or none.
    foil_normalization: StitchFoilNormalization | None = None
    allow_extrapolation: bool = False
    #: Base acquisition energy, frozen from admitted metadata, before any fitted offset.
    metadata_energy_eV: float | None = None
    #: The effective user mask must match the admitted setup or captured recipe bytes.
    expected_mask_sha256: str | None = None
    #: HOT-PIXEL-MASK-1229: each scan's hot pixels (this cutoff) and dead pixels are masked, found once from its first
    #: ``unchanged_frames`` frames (native records; ``bad_pixels``); None and False: neither
    hot_pixel_cutoff: float | None = None
    dead_pixels: bool = False
    unchanged_frames: int = DEFAULT_UNCHANGED_FRAMES

    @property
    def bad_pixels(self) -> BadPixelPolicy:
        return BadPixelPolicy(self.hot_pixel_cutoff, self.dead_pixels, self.unchanged_frames)
    _mask_receipt: object = field(init=False, default=None, repr=False)
    _dark_receipt: object = field(init=False, default=None, repr=False)
    _flat_receipt: object = field(init=False, default=None, repr=False)
    #: the detector's own mask the dark and flat checks left out (``native_detector_mask``); not identity
    _detector_mask: object = field(init=False, default=None, repr=False, compare=False)
    backend: str = field(init=False, default="xu_hist")
    method: str = field(init=False, default="numpy_histogram_center_v1")
    use_detector_mask: bool = field(init=False, default=True)
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        _native_plan_fields(self)
        if type(self.allow_extrapolation) is not bool:
            raise TypeError("allow_extrapolation must be an exact bool")
        if self.metadata_energy_eV is not None and (
            not self.native_records or isinstance(self.metadata_energy_eV, bool)
            or not isinstance(self.metadata_energy_eV, (int, float))
            or not math.isfinite(self.metadata_energy_eV) or self.metadata_energy_eV <= 0
        ):
            raise ValueError('native metadata energy must be finite and positive')
        if type(self.frame_screen) is not FrameScreenPolicy:
            raise TypeError("frame screen must be an exact FrameScreenPolicy")
        if not self.native_records and (self.dark_path is not None or self.flat_path is not None):
            raise ValueError("XU dark and flat corrections require native records")
        _polarization_field(self)
        _detector_image_fields(self)
        _gi_field(self)
        if self.q_min_A_inverse is not None or self.q_max_A_inverse is not None:
            if (type(self.q_min_A_inverse) is not float or type(self.q_max_A_inverse) is not float
                    or self.unit != "q_A^-1" or self.radial_range not in
                    (None, (self.q_min_A_inverse, self.q_max_A_inverse))):
                raise TypeError("legacy XU bounds require two floats and no competing range")
            object.__setattr__(self, "radial_range", (self.q_min_A_inverse, self.q_max_A_inverse))
        object.__setattr__(self, "radial_range", _range(self.radial_range, "radial range", required=not self.native_records))
        if (
            type(self.calibration) is not XuStitchCalibrationReceipt
            or type(self.effective_geometry)
            is not XuStitchEffectiveGeometryProjection
            or self.effective_geometry.asset_semantic_fingerprint
            != self.calibration.semantic_fingerprint
            or self.unit not in ({"q_A^-1", "2th_deg"} if self.native_records else {"q_A^-1"})
            or type(self.npt_1d) is not int
            or not 1 <= self.npt_1d <= _MAX_AXIS_POINTS
            or (
                self.monitor_selector is not None
                and type(self.monitor_selector) is not MetadataColumnSelector
            )
            or type(self.max_frame_bytes) is not int
            or not 1 <= self.max_frame_bytes <= 4 * 1024 * 1024 * 1024
        ):
            raise TypeError("XU Stitch operation plan is invalid")
        if not self.native_records and self.calibration.projection.value["version"] != 1:
            raise ValueError("non-native XU plans require canonical version 1 calibration")
        _xu_map_fields(self)
        _map_axis_fields(self)
        _chi_window_field(self)
        _foil_normalization_field(self)
        object.__setattr__(
            self,
            "fingerprint",
            module_plan_fingerprint(
                ModuleKind.STITCH,
                (
                    "stitch-operation-plan-v2-xu-hist",
                    self.backend,
                    self.mode,
                    self.unit,
                    self.method,
                    self.radial_range,
                    self.npt_1d,
                    None
                    if self.monitor_selector is None
                    else (
                        self.monitor_selector.name,
                        self.monitor_selector.occurrence,
                    ),
                    self.use_detector_mask,
                    self.max_frame_bytes,
                    self.calibration.fingerprint,
                    self.effective_geometry.fingerprint,
                    self.frame_screen.identity(),
                ) + _xu_corrections_identity(self) + _gi_identity(self)
                + (native_plan_identity(self) if self.native_records else ())
                # a 1-D plan keeps the identity it had
                + (() if self.mode == "1d" else (("xu-map-v1",) + _xu_map_grid(self),))
                + _map_axis_identity(self) + _chi_window_identity(self)
                + _foil_normalization_identity(self)
                + ((("xu-allow-extrapolation", True),) if self.allow_extrapolation else ()),
            ),
        )

def _xu_map_fields(plan):
    """A Stitch 2D's map (native records, no GI): its points and its χ range; a 1-D plan has none."""
    if plan.mode not in {"1d", "2d"}:
        raise ValueError("stitch mode must be '1d' or '2d'")
    azimuth = _range(plan.azimuth_range, "azimuth range", required=False)  # None: the frames' χ extent
    if plan.mode == "1d":
        if azimuth is not None:
            raise ValueError("a 1-D Stitch plan cannot carry an azimuth range")
        return
    if not plan.native_records:
        raise ValueError("an xrayutilities Stitch 2D is a native record")
    for name in ("npt_rad_2d", "npt_azim_2d"):
        value = getattr(plan, name)
        if type(value) is not int or not 1 <= value <= _MAX_AXIS_POINTS:
            raise ValueError(f"{name} must be a bounded positive exact integer")
    if plan.npt_rad_2d * plan.npt_azim_2d > _MAX_2D_POINTS:
        raise ValueError("2-D Stitch output exceeds the bounded artifact point limit")
    object.__setattr__(plan, "azimuth_range", azimuth)


def _xu_map_grid(plan):
    """The map's (radial points, χ points, χ range) of an xrayutilities Stitch 2D."""
    return plan.npt_rad_2d, plan.npt_azim_2d, plan.azimuth_range


def _xu_corrections_identity(plan):
    """Only a corrected XU plan changes its identity; an uncorrected one keeps the old one."""
    if plan.polarization_factor is None and plan._dark_receipt is None and plan._flat_receipt is None:
        return ()
    return (("xu-corrections-v1", plan.polarization_factor,
             None if plan._dark_receipt is None else plan._dark_receipt.fingerprint,
             None if plan._flat_receipt is None else plan._flat_receipt.fingerprint),
            ) + _flat_cutoff_identity(plan)


def _gi_field(plan):
    if plan.gi is None:
        return
    if type(plan.gi) is not StitchGI:
        raise TypeError("Stitch GI must be an exact StitchGI")
    if not plan.native_records or plan.unit != "q_A^-1":
        raise ValueError("a GI cut is written beside I(q) by a native Stitch in Q")



def _refuse_held_gi_refraction(gi) -> None:
    """Hold operation refraction until the measured q_ip cut has its own eligibility and bounds (event 4, B1)."""
    corrections = None if gi is None else gi.corrections
    if corrections is not None and corrections.refraction:
        raise StitchOperationRefused(
            "STITCH_GI_REFRACTION_HELD",
            "Stitch applies the GI intensity corrections but not yet refraction: turn refraction off in the GI "
            "corrections",
        )


def _refuse_pre_frame_gi_calibration(plan, project_root) -> None:
    """GI-NATIVE-PRE-FRAME-CALIBRATION (his ruling 2026-11-29, "Guard corrected runs"): a corrected native GI Stitch
    refuses a pyFAI calibration whose xrayutilities half saved beside it (``<name>.xu.json``) records the frame of a
    pair fitted before Stitch's camera frame. That calibration's lab is turned 180 degrees about the beam from the one
    the corrections read, so a frame across the horizon would correct its physically blocked half. A calibration
    without its xrayutilities half is not judged; an uncorrected GI Stitch keeps its released behaviour."""
    if plan.gi is None or getattr(plan.gi, "corrections", None) is None:
        return
    if plan.geometry.request.kind is not StitchGeometryKind.PYFAI_GONIOMETER_JSON:
        return
    calibration = Path(plan.geometry.resolved_path)
    from xrd_tools.integrate.calibration_setup import read_calibration_setup
    from xrd_tools.integrate.stitch_calibration import xu_partner_path

    if not xu_partner_path(calibration).is_file():
        return
    try:
        setup = read_calibration_setup(calibration, project_root)
    except (OSError, ValueError, TypeError) as error:
        raise StitchOperationRefused("GI_CALIBRATION_SETUP_INVALID", str(error)) from error
    if setup.primary_sha256 != plan.geometry.sha256:
        raise StitchOperationRefused("GEOMETRY_REVISION_CHANGED", "geometry changed during GI setup validation")
    if setup.preframe:
        partner = setup.partner_path
        raise StitchOperationRefused(
            "GI_CALIBRATION_PRE_FRAME",
            f"the calibration {calibration.name} was fitted before Stitch's camera frame (its xrayutilities half "
            f"{partner.name} records the old frame), so GI corrections would read its detector turned 180° about the "
            "beam: calibrate again with the detector's camera (17-2: x−, z+), or run the corrections with "
            f"xrayutilities on {partner.name}",
        )


def _gi_identity(plan):
    """Only a GI plan changes its identity; every other plan keeps the one it had."""
    return () if plan.gi is None else (plan.gi.identity(),)


def _map_axis_fields(plan):
    """A native Stitch 2D's map axis (Q or 2θ; Q with GI) and its range; any other plan has none."""
    if type(plan.map_unit) is not str:
        raise TypeError("the map unit must be a string")
    if not (plan.native_records and plan.mode == "2d"):
        if (plan.map_unit, plan.map_radial_range) != ("q_A^-1", None):
            raise ValueError("only a native Stitch 2D has a map axis of its own")
        return
    if plan.map_unit not in {"q_A^-1", "2th_deg"} or (plan.gi is not None and plan.map_unit != "q_A^-1"):
        raise ValueError("a Stitch 2D map is binned in Q or 2theta (Q with GI)")
    object.__setattr__(plan, "map_radial_range", _range(plan.map_radial_range, "map radial range", required=False))


def _map_axis_identity(plan):
    """A native Stitch 2D's map axis; a 1-D plan keeps the identity it had."""
    if not (plan.native_records and plan.mode == "2d"):
        return ()
    return (("map-axis-v1", plan.map_unit, plan.map_radial_range),)


def _chi_window_field(plan):
    """A native Stitch's I(q) χ window (°), as Int 1D's azimuthal range: a finite ordered pair, in each
    backend's χ (xrayutilities' is pyFAI's, pixel for pixel); None: every χ."""
    window = _range(plan.azimuth_range_1d, "I(q) χ window", required=False)
    if window is not None and not plan.native_records:
        raise ValueError("I(q)'s χ window goes with a native Stitch")
    object.__setattr__(plan, "azimuth_range_1d", window)


def _chi_window_identity(plan):
    """Only a χ-windowed plan changes its identity; every χ keeps the one it had."""
    return () if plan.azimuth_range_1d is None else (("i-q-chi-window-v1", plan.azimuth_range_1d),)


def _foil_normalization_field(plan):
    """A foil correction divides by the exposure with no monitor, or by a monitor before the foils with no
    exposure: an exposure is never combined with a monitor, which already counts over it."""
    foil = plan.foil_normalization
    if foil is None:
        return
    if type(foil) is not StitchFoilNormalization:
        raise TypeError("a foil correction must be an exact StitchFoilNormalization")
    if (foil.exposure_selector is None) is (plan.monitor_selector is None):
        raise ValueError(
            "a foil correction takes the exposure with no monitor (Foil transmission × exposure), or a monitor "
            "before the foils with no exposure (Monitor × foil transmission)")
    if plan.monitor_selector == foil.foil_selector:
        raise ValueError("the monitor and foil columns must be distinct")
    if foil.transmission_selector is not None and plan.monitor_selector == foil.transmission_selector:
        raise ValueError("the monitor and transmission columns must be distinct")


def _foil_normalization_identity(plan):
    """Only a foil-corrected plan changes its identity; None and the monitor alone keep the one they had, and so does
    a foil choice that names no transmission column."""
    foil = plan.foil_normalization
    if foil is None:
        return ()
    identity = ("beam-normalization-v1", foil.mode(), (foil.foil_selector.name, foil.foil_selector.occurrence),
                None if foil.exposure_selector is None
                else (foil.exposure_selector.name, foil.exposure_selector.occurrence),
                foil.absorption_lengths)
    if foil.transmission_selector is not None:
        identity += (("recorded-transmission-v1", foil.transmission_selector.name,
                      foil.transmission_selector.occurrence),)
    return (identity,)


def _foil_normalization_record(plan):
    foil = plan.foil_normalization
    return {
        "mode": foil.mode(),
        "foil_selector": {"name": foil.foil_selector.name, "occurrence": foil.foil_selector.occurrence},
        "exposure_selector": (None if foil.exposure_selector is None else
                              {"name": foil.exposure_selector.name,
                               "occurrence": foil.exposure_selector.occurrence}),
        "absorption_lengths": list(foil.absorption_lengths),
        **({} if foil.transmission_selector is None else {"transmission_selector": {
            "name": foil.transmission_selector.name, "occurrence": foil.transmission_selector.occurrence}}),
    }


def _foil_backend_kwargs(plan) -> dict:
    """The backends' foil keywords, only when the plan has a foil correction (a default call is unchanged)."""
    foil = plan.foil_normalization
    if foil is None:
        return {}
    return dict(foil_key=foil.foil_selector.name,
                exposure_key=None if foil.exposure_selector is None else foil.exposure_selector.name,
                absorption_lengths=foil.absorption_lengths,
                # a recorded transmission's column, only when the plan names one (NORMALIZATION-TRANSM-1229)
                **({} if foil.transmission_selector is None else {"transmission_key": foil.transmission_selector.name}))


def _foil_column_words(plan, recorded: bool) -> str:
    """The columns a foil correction read for one member, for a refusal: its monitor, its foil (or, when it
    records its transmission, that column), its exposure."""
    foil = plan.foil_normalization
    return ", ".join(f"{label} {selector.name!r}" for label, selector in (
        ("monitor", plan.monitor_selector),
        ("transmission", foil.transmission_selector) if recorded else ("foil", foil.foil_selector),
        ("exposure", foil.exposure_selector)) if selector is not None)


def _transmission_records(plan, source, tables) -> tuple[bool, ...]:
    """NORMALIZATION-TRANSM-1229: whether each member records its transmission, from its own physical column names
    as its admitted table's read found them (never the scan-start motors its columns are joined with); all False
    when the plan names no transmission column."""
    foil = plan.foil_normalization
    if foil is None or foil.transmission_selector is None:
        return (False,) * len(tables)
    flags = []
    for table in tables:
        try:
            flags.append(records_transmission(metadata_table_physical_names(table), foil.transmission_selector.name))
        except BeamNormalizationRefused as error:
            raise StitchOperationRefused(error.code, str(error)) from None
    return tuple(flags)


def _check_recorded_transmission(plan, member, table) -> None:
    """A member's recorded transmission over its selected frames, before its record's generic value check (which
    names any non-finite value) and with its exposure or monitor, so the owner's refusal order holds: an exposure that
    is not positive is named before a transmission above 1, as before the foil codes (review event 1)."""
    foil = plan.foil_normalization
    if not member.selected_labels:
        return
    wanted = tuple(selector for selector in (plan.monitor_selector, foil.transmission_selector,
                                             foil.exposure_selector) if selector is not None)
    positions, columns = _manifest_numeric_lookup(table, wanted)
    values = {(selector.name, selector.occurrence): column for selector, column in columns}

    def column(selector):
        if selector is None:
            return None
        try:
            return [float(values[(selector.name, selector.occurrence)][positions[label]])
                    for label in member.selected_labels]
        except KeyError as error:
            raise StitchOperationRefused("SOURCE_IDENTITY_MISMATCH",
                                         "selected label is outside its metadata table") from error
    try:
        frame_divisors(len(member.selected_labels), monitor=column(plan.monitor_selector),
                       transmission=column(foil.transmission_selector), exposure=column(foil.exposure_selector))
    except BeamNormalizationRefused as error:
        raise StitchOperationRefused(error.code, f"{error} ({_foil_column_words(plan, True)})") from None


def _foil_divisors(plan, manifest, recorded=()) -> np.ndarray | None:
    """The run's per-frame divisors under its foil correction, from the exact input manifest, so a bad column
    refuses before any integration (the backends compute each frame's again, with the same function).
    ``recorded``: each member's bound decision (NORMALIZATION-TRANSM-1229); when one records its transmission, each
    member is divided by its own source, else every frame by its codes in one call, as before."""
    foil = plan.foil_normalization
    if foil is None:
        return None
    if any(recorded):
        members = manifest.members if type(manifest) is StitchGroupManifestReceipt else (manifest,)
        parts = []
        for member, flag in zip(members, recorded, strict=True):
            member_rows = [{(name, occurrence): value for name, occurrence, value in contribution.values}
                           for contribution in member.contributions]

            def member_column(selector):
                return None if selector is None else [row[(selector.name, selector.occurrence)]
                                                      for row in member_rows]
            try:
                parts.append(frame_divisors(
                    len(member_rows), monitor=member_column(plan.monitor_selector),
                    exposure=member_column(foil.exposure_selector),
                    **(dict(transmission=member_column(foil.transmission_selector)) if flag else
                       dict(foil=member_column(foil.foil_selector), absorption_lengths=foil.absorption_lengths))))
            except BeamNormalizationRefused as error:
                raise StitchOperationRefused(error.code, f"{error} ({_foil_column_words(plan, flag)})") from None
        return np.concatenate(parts)
    rows = [{(name, occurrence): value for name, occurrence, value in contribution.values}
            for contribution in manifest.contributions]

    def column(selector):
        return None if selector is None else [row[(selector.name, selector.occurrence)] for row in rows]
    try:
        return frame_divisors(len(rows), monitor=column(plan.monitor_selector), foil=column(foil.foil_selector),
                              exposure=column(foil.exposure_selector),
                              absorption_lengths=foil.absorption_lengths)
    except BeamNormalizationRefused as error:
        names = ", ".join(f"{label} {selector.name!r}" for label, selector in (
            ("monitor", plan.monitor_selector), ("foil", foil.foil_selector),
            ("exposure", foil.exposure_selector)) if selector is not None)
        raise StitchOperationRefused(error.code, f"{error} ({names})") from None


def _flat_cutoff_identity(plan):
    """A flat cutoff away from 10 % changes the identity; the default keeps the old one."""
    if plan._flat_receipt is None or plan.flat_min_fraction == DEFAULT_MIN_FLAT_FRACTION:
        return ()
    return (("flat-min-fraction", plan.flat_min_fraction),)


def _correction_fields(plan):
    if type(plan.correct_solid_angle) is not bool:
        raise TypeError("correct_solid_angle must be an exact bool")
    _polarization_field(plan)
    if plan.error_model not in STITCH_ERROR_MODELS:
        raise ValueError(f"Stitch error model must be one of {STITCH_ERROR_MODELS}")
    _detector_image_fields(plan)


def _polarization_field(plan):
    factor = plan.polarization_factor
    if factor is not None:
        if (isinstance(factor, bool) or not isinstance(factor, (int, float))
                or not math.isfinite(factor) or not -1.0 <= factor <= 1.0):
            raise ValueError("polarization factor must be a finite number from -1 to 1, or None")
        object.__setattr__(plan, "polarization_factor", float(factor))


def _detector_image_fields(plan):
    fraction = plan.flat_min_fraction
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0.0 <= fraction < 1.0):
        raise ValueError("the flat cutoff must be a number from 0 to below 1")
    object.__setattr__(plan, "flat_min_fraction", float(fraction))
    # the calibrated detector's own mask, left out of the checks' counts here and again at the run (S3c)
    mask = (native_detector_mask(plan) if plan.dark_path is not None or plan.flat_path is not None else None)
    object.__setattr__(plan, "_detector_mask", mask)
    for role in ("dark", "flat"):
        path = getattr(plan, f"{role}_path")
        if path is not None:
            receipt, _pixels = capture_detector_image(path, role, plan.max_frame_bytes,
                                                      plan.flat_min_fraction, detector_mask=mask)
            object.__setattr__(plan, f"{role}_path", receipt.lexical_path)
            object.__setattr__(plan, f"_{role}_receipt", receipt)


def _native_plan_fields(plan):
    if type(plan.native_records) is not bool:
        raise TypeError("native_records must be an exact bool")
    if plan.conditioning is not None and type(plan.conditioning) is not StitchConditioning:
        raise TypeError("conditioning must be exact StitchConditioning")
    if not plan.native_records and (plan.conditioning is not None or plan.mask_path is not None):
        raise ValueError("native conditioning and mask require native_records")
    if plan.native_records and plan.conditioning is None:
        object.__setattr__(plan, "conditioning", StitchConditioning("off"))
    policy = BadPixelPolicy(plan.hot_pixel_cutoff, plan.dead_pixels, plan.unchanged_frames)  # the owner's checks
    if policy.active and not plan.native_records:
        raise ValueError("hot- or dead-pixel masking requires native_records")
    object.__setattr__(plan, "hot_pixel_cutoff", policy.hot_cutoff)
    expected_mask = plan.expected_mask_sha256
    if expected_mask is not None:
        _sha256(expected_mask, "expected mask digest")
        if plan.mask_path is None:
            raise ValueError("an expected mask digest requires a mask path")
    if plan.mask_path is not None:
        receipt = capture_mask(plan.mask_path, expected_sha256=expected_mask)
        object.__setattr__(plan, "mask_path", receipt.lexical_path)
        object.__setattr__(plan, "_mask_receipt", receipt)


def _required_stitch_selectors(
    plan: StitchOperationPlan | XuStitchOperationPlan,
    table_names: tuple[str, ...] = (),
    recorded: bool = False,
) -> tuple[MetadataColumnSelector, ...]:
    """``recorded``: the member records its transmission (NORMALIZATION-TRANSM-1229), so it reads that column in place
    of its foil column."""
    if type(plan) is StitchOperationPlan:
        requested = tuple(
            MetadataColumnSelector(name, 0)
            for _position, name in plan.geometry.request.source_motors
        )
    elif type(plan) is XuStitchOperationPlan:
        acquisition = plan.calibration.projection.value["acquisition"]
        requested = tuple(
            MetadataColumnSelector(str(name), 0)
            for name in acquisition["source_motors"].values()
            if name is not None  # a single 2θ arm reads no nu
        )
        energy_name = str(acquisition["source_energy_selector"])
        energy_count = table_names.count(energy_name)
        if energy_count > 1:
            raise StitchOperationRefused(
                "AMBIGUOUS_METADATA_SELECTOR",
                f"metadata column {energy_name!r} must occur at most once",
            )
        if energy_count == 1 and not plan.native_records:
            requested += (MetadataColumnSelector(energy_name, 0),)
    else:
        raise TypeError("stitch selectors require an exact Stitch plan")
    requested += (() if plan.monitor_selector is None else (plan.monitor_selector,))
    if plan.foil_normalization is not None:  # decision 4's foil choices: the foil status and any exposure
        foil = plan.foil_normalization
        requested += tuple(selector for selector in (
            foil.transmission_selector if recorded and foil.transmission_selector is not None else foil.foil_selector,
            foil.exposure_selector) if selector is not None)
    if plan.gi is not None:  # the incidence (and xrayutilities' sample circles), per frame
        requested += tuple(MetadataColumnSelector(name, 0) for name in plan.gi.metadata_names())
    return tuple(
        sorted(
            {
                (selector.name, selector.occurrence): selector
                for selector in requested
            }.values(),
            key=lambda selector: (selector.name, selector.occurrence),
        )
    )


def _xu_energy_selector(
    plan: XuStitchOperationPlan,
    table_names: tuple[str, ...],
) -> MetadataColumnSelector | None:
    if plan.native_records:
        # Each member's optional energy is bound independently by native provenance.
        return None
    name = str(
        plan.calibration.projection.value["acquisition"][
            "source_energy_selector"
        ]
    )
    count = table_names.count(name)
    if count > 1:
        raise StitchOperationRefused(
            "AMBIGUOUS_METADATA_SELECTOR",
            f"metadata column {name!r} must occur at most once",
        )
    return None if count == 0 else MetadataColumnSelector(name, 0)


def _xu_observations(
    plan: XuStitchOperationPlan,
    manifest: StitchInputManifestReceipt,
    energy_selector: MetadataColumnSelector | None,
) -> XuStitchScienceObservations:
    asset = plan.calibration.projection.value
    acquisition = asset["acquisition"]
    validation = asset["validation"]
    # None: the circle a single 2θ arm holds at zero
    del_key, nu_key = (None if acquisition["source_motors"][circle] is None
                       else (str(acquisition["source_motors"][circle]), 0) for circle in ("del", "nu"))
    monitor_key = (
        None
        if plan.monitor_selector is None
        else (plan.monitor_selector.name, plan.monitor_selector.occurrence)
    )
    energy_key = (
        None
        if energy_selector is None
        else (energy_selector.name, energy_selector.occurrence)
    )
    del_values: list[float] = []
    nu_values: list[float] = []
    energy_values: list[float] = []
    extrapolation_count = 0
    validated_extrapolation_count = 0
    validated = validation["validated_scan_domain_source_deg"]
    control = validation["control_domain_source_deg"]
    # a refined calibration's scans are checked against the energy they recorded
    expected_energy = float(acquisition.get("source_energy_eV", acquisition["energy_eV"]))
    for contribution in manifest.contributions:
        values = {
            (name, occurrence): value
            for name, occurrence, value in contribution.values
        }
        try:
            del_value = 0.0 if del_key is None else float(values[del_key])
            nu_value = 0.0 if nu_key is None else float(values[nu_key])
        except KeyError as error:
            raise StitchOperationRefused(
                "UNBOUND_METADATA_SELECTOR",
                "XU angle metadata is absent from the exact input manifest",
            ) from error
        if not (
            float(validated["del"][0])
            <= del_value
            <= float(validated["del"][1])
            and float(validated["nu"][0])
            <= nu_value
            <= float(validated["nu"][1])
        ):
            if not plan.allow_extrapolation:
                raise StitchOperationRefused(
                    "XU_CALIBRATION_DOMAIN_EXCEEDED",
                    "selected source angles exceed the validated XU domain",
                )
            validated_extrapolation_count += 1
        if not (
            float(control["del"][0])
            <= del_value
            <= float(control["del"][1])
            and float(control["nu"][0])
            <= nu_value
            <= float(control["nu"][1])
        ):
            extrapolation_count += 1
        if monitor_key is not None and values[monitor_key] <= 0:
            raise StitchOperationRefused(
                "INVALID_MONITOR_VALUE",
                "Stitch monitor values must be finite and strictly positive",
            )
        if energy_key is not None:
            energy = float(values[energy_key])
            if (
                energy <= 0
                or abs(energy - expected_energy) > 0.001 * expected_energy
            ):
                raise StitchOperationRefused(
                    "XU_SOURCE_ENERGY_CONFLICT",
                    "source energy conflicts with the calibrated XU energy",
                )
            energy_values.append(energy)
        del_values.append(del_value)
        nu_values.append(nu_value)
    return XuStitchScienceObservations(
        (float(min(del_values)), float(max(del_values))),
        (float(min(nu_values)), float(max(nu_values))),
        (
            None
            if not energy_values
            else (float(min(energy_values)), float(max(energy_values)))
        ),
        extrapolation_count,
        XuStitchScienceObservations.extrapolation_warnings(extrapolation_count, validated_extrapolation_count),
        validated_extrapolation_count,
    )


def _engine_version() -> str:
    try:
        return importlib.metadata.version("pyFAI")
    except importlib.metadata.PackageNotFoundError:
        try:
            import pyFAI

            return str(pyFAI.version)
        except (ImportError, AttributeError):
            return "unavailable"


def _effective_poni_calibration(
    geometry: StitchGeometryReceipt,
    raw: bytes,
) -> dict[str, object] | None:
    """Return the strict effective PONI projection bound to one receipt."""

    if geometry.request.kind is not StitchGeometryKind.PONI:
        return None
    from xrd_tools.integrate.calibration import (
        detector_calibration_projection,
        load_detector_calibration,
    )

    calibration = load_detector_calibration(
        geometry.resolved_path,
        data=raw,
    )
    projection = detector_calibration_projection(calibration)
    # Force a finite JSON-native value at the provenance boundary.
    return json.loads(json.dumps(
        projection,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ))


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _provenance(
    source: ModuleSourceReceipt,
    output: ModuleOutputRequest,
    plan: StitchOperationPlan,
    manifest: StitchInputManifestReceipt,
    geometry_relative_path: str,
    *,
    preparation: dict | None = None,
) -> dict[str, object]:
    geometry = plan.geometry
    geometry_request = geometry.request
    selector = plan.monitor_selector
    geometry_projection: dict[str, object] = {
        "kind": geometry_request.kind.value,
        "relative_path": geometry_relative_path,
        "byte_count": geometry.byte_count,
        "sha256": geometry.sha256,
        "receipt_fingerprint": geometry.fingerprint,
        "source_motors": [list(item) for item in geometry_request.source_motors],
        "reference_motor_positions": [
            [name, value]
            for name, value in geometry_request.reference_motor_positions
        ],
        "image_orientation": {
            "rotation": geometry_request.image_rotation,
            "flip_vertical": False,
            "flip_horizontal": geometry_request.image_flip,
            "transpose": False,
        },
        "base_preset": geometry_request.base_preset,
    }
    effective_calibration = _effective_poni_calibration(
        geometry,
        geometry.content,
    )
    if effective_calibration is not None:
        geometry_projection["effective_calibration"] = effective_calibration
    value = {
        "schema_version": "stitch-operation-v1",
        "kind": "stitch",
        "source": {
            "source_fingerprint": (source.fingerprint if type(source) is ModuleSourceGroupReceipt
                                   else source.analysis.source_fingerprint),
            "module_source_fingerprint": source.fingerprint,
            "metadata_table_fingerprint": source.table_fingerprint,
            "selected_labels": list(source.selected_labels),
            "input_manifest": manifest.to_provenance(),
        },
        "geometry": geometry_projection,
        "plan": {
            "backend": plan.backend,
            "mode": plan.mode,
            "npt_1d": plan.npt_1d,
            "npt_rad_2d": plan.npt_rad_2d,
            "npt_azim_2d": plan.npt_azim_2d,
            "radial_range": None if plan.radial_range is None else list(plan.radial_range),
            "azimuth_range": (
                None if plan.azimuth_range is None else list(plan.azimuth_range)
            ),
            "unit": plan.unit,
            **({} if not (plan.native_records and plan.mode == "2d") else {
                "map_unit": plan.map_unit,
                "map_radial_range": None if plan.map_radial_range is None else list(plan.map_radial_range)}),
            # I(q)'s χ window, only when it has one (every χ otherwise, as before)
            **({} if plan.azimuth_range_1d is None else {"azimuth_range_1d": list(plan.azimuth_range_1d)}),
            # decision 4's foil choices, only when the plan has one
            **({} if plan.foil_normalization is None else {"foil_normalization": _foil_normalization_record(plan)}),
            "method": plan.method,
            "monitor_selector": (
                None
                if selector is None
                else {"name": selector.name, "occurrence": selector.occurrence}
            ),
            "use_detector_mask": plan.use_detector_mask,
            "streaming_multigeometry": True,
            "frame_screen": plan.frame_screen.to_provenance(),
            "sample_position": plan.sample_position,
            "corrections": {
                "solid_angle": plan.correct_solid_angle,
                "polarization_factor": plan.polarization_factor,
                "error_model": plan.error_model,
                "dark": (None if plan._dark_receipt is None
                         else plan._dark_receipt.to_provenance(Path(manifest.project_root))),
                "flat": (None if plan._flat_receipt is None
                         else plan._flat_receipt.to_provenance(Path(manifest.project_root))),
            },
            "max_frame_bytes": plan.max_frame_bytes,
            "plan_fingerprint": plan.fingerprint,
        },
        "engine": {"pyfai": _engine_version(), "numpy": np.__version__},
        "output": {"kind": output.kind.value},
        "holds": list(native_stitch_holds(plan.gi, mode=plan.mode, chi_window=plan.azimuth_range_1d)),
    }
    return native_provenance(value, source, output, plan, manifest, preparation=preparation)


def _xu_provenance(
    source: ModuleSourceReceipt,
    output: ModuleOutputRequest,
    plan: XuStitchOperationPlan,
    manifest: StitchInputManifestReceipt,
    observations: XuStitchScienceObservations,
    energy_selector: MetadataColumnSelector | None,
    *,
    preparation: dict | None = None,
) -> dict[str, object]:
    receipt = plan.calibration
    asset = receipt.projection.value
    requirements = XuRuntimeRequirements()
    monitor = plan.monitor_selector
    effective = plan.effective_geometry.to_provenance()
    effective["asset_semantic_fingerprint"] = receipt.semantic_fingerprint
    effective["acquisition"] = _portable_json_value(asset["acquisition"])
    effective["xrayutilities"] = _portable_json_value(asset["xrayutilities"])
    observed = observations.to_provenance()
    observed.update(
        {
            "selected_frame_count": len(source.selected_labels),
            "source_energy_selector": (
                None
                if energy_selector is None
                else {
                    "name": energy_selector.name,
                    "occurrence": energy_selector.occurrence,
                }
            ),
            "monitor_selector": (
                None
                if monitor is None
                else {"name": monitor.name, "occurrence": monitor.occurrence}
            ),
        }
    )
    value = {
        "schema_version": "stitch-operation-v2-xu-intent",
        "kind": "stitch",
        "backend": "xu_hist",
        "source": {
            "source_fingerprint": (source.fingerprint if type(source) is ModuleSourceGroupReceipt
                                   else source.analysis.source_fingerprint),
            "module_source_fingerprint": source.fingerprint,
            "metadata_table_fingerprint": source.table_fingerprint,
            "selected_labels": list(source.selected_labels),
            "input_manifest": manifest.to_provenance(),
        },
        "asset": {
            "lexical_relative_path": receipt.lexical_relative_path,
            "resolved_relative_path": receipt.resolved_relative_path,
            "byte_count": receipt.byte_count,
            "raw_sha256": receipt.raw_sha256,
            "semantic_fingerprint": receipt.semantic_fingerprint,
            "receipt_fingerprint": receipt.fingerprint,
        },
        "effective_geometry": effective,
        "detector": _portable_json_value(asset["detector"]),
        "corrections": _portable_json_value(asset["corrections"]),
        "plan": {
            "backend": plan.backend,
            **({"allow_extrapolation": True} if plan.allow_extrapolation else {}),
            "mode": plan.mode,
            "unit": plan.unit,
            "method": plan.method,
            "radial_range": None if plan.radial_range is None else list(plan.radial_range),
            "npt_1d": plan.npt_1d,
            "monitor_selector": (
                None
                if monitor is None
                else {"name": monitor.name, "occurrence": monitor.occurrence}
            ),
            "use_detector_mask": plan.use_detector_mask,
            "max_frame_bytes": plan.max_frame_bytes,
            "frame_screen": plan.frame_screen.to_provenance(),
            **({} if not _xu_corrections_identity(plan) else {"corrections": {
                "polarization_factor": plan.polarization_factor,
                "dark": (None if plan._dark_receipt is None
                         else plan._dark_receipt.to_provenance(Path(manifest.project_root))),
                "flat": (None if plan._flat_receipt is None
                         else plan._flat_receipt.to_provenance(Path(manifest.project_root))),
            }}),
            "asset_receipt_fingerprint": receipt.fingerprint,
            "effective_geometry_fingerprint": plan.effective_geometry.fingerprint,
            "plan_fingerprint": plan.fingerprint,
            # I(q)'s χ window, only when it has one (every χ otherwise, as before)
            **({} if plan.azimuth_range_1d is None else {"azimuth_range_1d": list(plan.azimuth_range_1d)}),
            # decision 4's foil choices, only when the plan has one
            **({} if plan.foil_normalization is None else {"foil_normalization": _foil_normalization_record(plan)}),
            **({} if plan.mode == "1d" else {"map": {
                "npt_rad_2d": plan.npt_rad_2d, "npt_azim_2d": plan.npt_azim_2d,
                # None (Auto): the frames' own χ extent, scouted when stitching
                "azimuth_range": None if plan.azimuth_range is None else list(plan.azimuth_range),
                "unit": plan.map_unit,
                "radial_range": None if plan.map_radial_range is None else list(plan.map_radial_range)}}),
        },
        "observations": observed,
        "runtime_requirements": {
            "xrayutilities_distribution_version": requirements.distribution_version,
            "xrayutilities_module_version": requirements.module_version,
            "numpy_version": requirements.numpy_version,
            "config_epsilon": requirements.config_epsilon,
            "config_digits": requirements.config_digits,
            "nthreads_effective": 1,
            "python_implementation": requirements.python_implementation,
            "python_min_version": list(requirements.python_min_version),
            "platform_systems": list(requirements.platform_systems),
            "runtime_policy": asset["xrayutilities"]["runtime_policy"],
        },
        "output": {
            "target": output.target,
            "kind": output.kind.value,
            "overwrite": output.overwrite.value,
            "output_fingerprint": output.fingerprint,
        },
        "holds": [
            "xu-2d-and-chi",
            "explicit-ub-and-sample-placement",
            "operator-configured-sample-circles",
            "generic-xu-diffractometers-and-detectors",
            "external-or-combined-masks",
            "sensor-parallax-xu-geometry",
            "xu-sigma-and-variance",
            "mixed-energy-grouped-xu-stitch",
            "historical-json-migration",
            "unvalidated-platforms-and-live-gates",
        ],
    }
    return native_provenance(value, source, output, plan, manifest, preparation=preparation)


@dataclass(eq=False, frozen=True, slots=True)
class StitchOperationRequest:
    module: ModuleOperationRequest
    plan: StitchOperationPlan | XuStitchOperationPlan
    manifest: StitchInputManifestReceipt
    provenance_json: str
    _claim: InitVar[object] = None
    #: The contributing frames' display facts its preparation bound, from the same layout read
    #: (``stitch_native.native_frame_members`` returns them); None: read them again.
    _preview_members: tuple | None = field(default=None, init=False, repr=False, compare=False)

    live_handoff: object | None = field(default=None, init=False, repr=False, compare=False)
    live_target_revision: object | None = field(default=None, init=False, repr=False, compare=False)
    live_assets: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self, _claim: object) -> None:
        if (
            _claim not in (_REQUEST_FACTORY, _PREPARED_REQUEST_FACTORY)
            or type(self.module) is not ModuleOperationRequest
            or self.module.kind is not ModuleKind.STITCH
            or type(self.plan) not in {StitchOperationPlan, XuStitchOperationPlan}
            or type(self.manifest) not in {StitchInputManifestReceipt, StitchGroupManifestReceipt}
            or type(self.provenance_json) is not str
            or self.module.plan_fingerprint != self.plan.fingerprint
            or self.manifest.module_source_fingerprint
            != self.module.source.fingerprint
            or tuple(item.label for item in self.manifest.contributions)
            != self.module.source.selected_labels
        ):
            raise TypeError("stitch operation request is invalid")
        if _claim is _PREPARED_REQUEST_FACTORY:
            self._prepared_checks()
            return
        table = _fresh_table(self.module.source)
        table_names = _table_names(table)
        tables = table if type(table) is tuple else (table,)
        recorded = _transmission_records(self.plan, self.module.source, tables)
        foil = self.plan.foil_normalization
        if foil is not None and foil.transmission_selector is not None and not any(recorded):
            # a preparation strips it then (NORMALIZATION-TRANSM-1229): one identity per output
            raise ValueError("stitch plan names a transmission column that no member records")
        member_required = tuple(_required_stitch_selectors(self.plan, table_names, recorded=flag)
                                for flag in recorded)
        for member, member_table, flag in zip(_source_members(self.module.source), tables, recorded, strict=True):
            if flag:
                _check_recorded_transmission(self.plan, member, member_table)
        expected_manifest = _capture_input_manifest(
            self.module.source,
            table,
            self.manifest.project_root,
            member_required[0],
            member_required,
        )
        if expected_manifest.fingerprint != self.manifest.fingerprint:
            raise ValueError(
                "stitch input manifest is not the exact bound source projection"
            )
        try:
            provenance = json.loads(self.provenance_json)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise TypeError("stitch operation provenance is invalid") from error
        if (
            type(provenance) is not dict
            or module_provenance_digest(ModuleKind.STITCH, provenance)
            != self.module.provenance_digest
        ):
            raise ValueError("stitch provenance does not match module request")
        if type(self.plan) is StitchOperationPlan:
            geometry_relative = _relative_locator(
                self.plan.geometry.resolved_path,
                Path(self.manifest.project_root),
                "geometry",
            )
            expected = _provenance(
                self.module.source,
                self.module.output,
                self.plan,
                self.manifest,
                geometry_relative,
            )
        else:
            if (
                self.module._xu_stitch_v2_bound is not True
                or self.plan.calibration.project_root
                != self.manifest.project_root
            ):
                raise ValueError("XU Stitch request lacks exact Project authority")
            energy_selector = _xu_energy_selector(self.plan, table_names)
            observations = _xu_observations(
                self.plan,
                self.manifest,
                energy_selector,
            )
            expected = _xu_provenance(
                self.module.source,
                self.module.output,
                self.plan,
                self.manifest,
                observations,
                energy_selector,
            )
        if provenance != expected:
            raise ValueError("stitch provenance is not the exact request projection")

    def _prepared_checks(self) -> None:
        """What a prepared request still checks without reading its sources again."""
        try:
            provenance = json.loads(self.provenance_json)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise TypeError("stitch operation provenance is invalid") from error
        if (
            type(provenance) is not dict
            or module_provenance_digest(ModuleKind.STITCH, provenance)
            != self.module.provenance_digest
        ):
            raise ValueError("stitch provenance does not match module request")
        if type(self.plan) is XuStitchOperationPlan and (
            self.module._xu_stitch_v2_bound is not True
            or self.plan.calibration.project_root != self.manifest.project_root
        ):
            raise ValueError("XU Stitch request lacks exact Project authority")

    @property
    def provenance(self) -> dict[str, object]:
        return json.loads(self.provenance_json)

    def __copy__(self):
        raise TypeError("stitch operation request is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("stitch operation request is not copyable")


def _admitted_tables(source: ModuleSourceReceipt, tables):
    """Reuse supplied tables that answer the admitted source receipts."""
    from xrd_tools.analysis.scan_operations import metadata_tables_answer

    members = _source_members(source)
    values = tables if type(tables) is tuple else (tables,)
    if len(values) != len(members) or not metadata_tables_answer(
        (member.analysis, member.table_fingerprint, table)
        for member, table in zip(members, values, strict=True)
    ):
        raise StitchOperationRefused(
            "SOURCE_IDENTITY_MISMATCH", "admitted metadata differs from the source receipt"
        )
    return values if type(source) is ModuleSourceGroupReceipt else values[0]


def _fresh_table(source: ModuleSourceReceipt):
    if type(source) is ModuleSourceGroupReceipt:
        tables = tuple(run_metadata_table(MetadataTablePlan(member.analysis.source_spec))
                       for member in source.members)
        return _admitted_tables(source, tables)
    table = run_metadata_table(MetadataTablePlan(source.analysis.source_spec))
    from xrd_tools.analysis.scan_operations import metadata_table_answers
    if not metadata_table_answers(source.analysis, source.table_fingerprint, table):
        # exact, or the same SPEC scan occurrence while later scans are written (NEXT-1219-SPEC-OCCURRENCE)
        raise StitchOperationRefused(
            "SOURCE_IDENTITY_MISMATCH", "source metadata no longer matches its receipt"
        )
    return table


def prepare_stitch_operation(
    source: ModuleSourceReceipt,
    output: ModuleOutputRequest,
    plan: StitchOperationPlan | XuStitchOperationPlan,
    *,
    project_root: str | Path,
    tables=None,
) -> StitchOperationRequest:
    """Bind exact source, geometry, plan, provenance, and output intent.

    ``tables`` are the metadata tables the caller just read and made ``source`` from (one per member):
    reused, not read again (PERF-STITCH-1); absent, they are read here.
    """

    if (
        type(source) not in {ModuleSourceReceipt, ModuleSourceGroupReceipt}
        or source.kind is not ModuleKind.STITCH
        or type(output) is not ModuleOutputRequest
        or type(plan) not in {StitchOperationPlan, XuStitchOperationPlan}
    ):
        raise TypeError("stitch preparation requires exact Stitch module values")
    _refuse_held_gi_refraction(plan.gi)
    if any(member.analysis.resolved_kind not in {
        SourceKind.SPEC,
        SourceKind.TIFF_SERIES,
        SourceKind.NEXUS_STACK,
        SourceKind.EIGER_MASTER,
    } for member in _source_members(source)):
        raise StitchOperationRefused(
            "SOURCE_KIND_UNSUPPORTED",
            "S1 Stitch accepts only an extensionless SPEC scan or TIFF series",
        )
    expected_kind = (
        AnalysisArtifactKind.STITCH_1D
        if plan.mode == "1d"
        else AnalysisArtifactKind.STITCH_2D
    )
    if output.kind is not expected_kind:
        raise StitchOperationRefused(
            "OUTPUT_KIND_MISMATCH", "Stitch mode and output artifact kind differ"
        )
    table = _fresh_table(source) if tables is None else _admitted_tables(source, tables)
    # this preparation's admitted facts (its tables, then its frame facts), never kept past it
    preparation = {"tables": table if type(table) is tuple else (table,)}
    if plan.native_records:
        from xrd_tools.analysis.stitch_native import source_energy_checks, native_energy_selection
        base = replace(plan, metadata_energy_eV=None)
        wavelength = native_energy_selection(base)['wavelength_m'] * 1e10
        checks = source_energy_checks(source, wavelength, tables=preparation['tables'],
                                      allow_calibration_override=True)
        energies = [value for check in checks for value in (check['range_eV'] or ())]
        try:
            selection = native_energy_selection(base, energies)
        except ValueError as error:
            raise StitchOperationRefused('STITCH_SOURCE_ENERGY_CONFLICT', str(error)) from error
        metadata_energy = selection['source_energy_eV'] if selection['source'] == 'metadata' else None
        if type(plan) is XuStitchOperationPlan:
            # Matching energy retains the exact historical XU record and identity.
            if math.isclose(selection['wavelength_m'] * 1e10, wavelength, rel_tol=1e-14):
                metadata_energy = None
        plan = replace(plan, metadata_energy_eV=metadata_energy)
        preparation['energy_checks'] = checks
    names = _table_names(table)
    tables = table if type(table) is tuple else (table,)
    # NORMALIZATION-TRANSM-1229: each member from its own columns; an output none of whose members records its
    # transmission keeps the plan, identity and record it had
    recorded = _transmission_records(plan, source, tables)
    if plan.foil_normalization is not None and plan.foil_normalization.transmission_selector is not None \
            and not any(recorded):
        plan = replace(plan, foil_normalization=replace(plan.foil_normalization, transmission_selector=None))
    member_required = tuple(_required_stitch_selectors(plan, names, recorded=flag) for flag in recorded)
    for member, member_table, required, flag in zip(_source_members(source), tables, member_required, recorded,
                                                    strict=True):
        member_names = _table_names(member_table)
        for selector in required:
            if selector.occurrence != 0 or member_names.count(selector.name) != 1:
                raise StitchOperationRefused("AMBIGUOUS_METADATA_SELECTOR",
                    f"metadata column {selector.name!r} must occur exactly once in every member")
            if selector not in member.resolved_selectors:
                raise StitchOperationRefused("UNBOUND_METADATA_SELECTOR", selector.name)
        options = dict(member.analysis.source_spec.options)
        if dict(options.get("read_image_kwargs", {})).get("rotation", 0) != 0:
            raise StitchOperationRefused("SOURCE_ORIENTATION_CONFLICT",
                "source rotation must be zero; Stitch owns image orientation")
        if flag:
            _check_recorded_transmission(plan, member, member_table)
    manifest = _capture_input_manifest(source, table, project_root, member_required[0], member_required)
    if type(plan) is StitchOperationPlan:
        _revalidate_geometry(plan.geometry)
        _refuse_pre_frame_gi_calibration(plan, project_root)
        if plan.monitor_selector is not None:
            monitor_key = (
                plan.monitor_selector.name,
                plan.monitor_selector.occurrence,
            )
            for contribution in manifest.contributions:
                values = {
                    (name, occurrence): value
                    for name, occurrence, value in contribution.values
                }
                if values[monitor_key] <= 0:
                    raise StitchOperationRefused(
                        "INVALID_MONITOR_VALUE",
                        "Stitch monitor values must be finite and strictly positive",
                    )
        _foil_divisors(plan, manifest, recorded)
        geometry_relative = _relative_locator(
            plan.geometry.resolved_path,
            Path(manifest.project_root),
            "geometry",
        )
        provenance = _provenance(
            source,
            output,
            plan,
            manifest,
            geometry_relative,
            preparation=preparation,
        )
        module = ModuleOperationRequest(
            source,
            output,
            plan.fingerprint,
            module_provenance_digest(ModuleKind.STITCH, provenance),
        )
    else:
        if plan.calibration.project_root != manifest.project_root:
            raise StitchOperationRefused(
                "XU_CALIBRATION_PROJECT_MISMATCH",
                "XU calibration and source must share the exact Project root",
            )
        energy_selector = _xu_energy_selector(plan, names)
        observations = _xu_observations(plan, manifest, energy_selector)
        _foil_divisors(plan, manifest, recorded)
        try:
            revalidate_xu_stitch_calibration(plan.calibration)
            runtime_owner = xu_runtime_session()
            with runtime_owner as session:
                effective = resolve_xu_stitch_effective_geometry(
                    plan.calibration,
                    session,
                    metadata_energy_eV=plan.metadata_energy_eV,
                ).projection
        except (
            XuRuntimeUnsupported,
            XuStitchCalibrationRefused,
            XuStitchScienceRefused,
        ) as error:
            raise StitchOperationRefused(error.code) from error
        expected_effective = (replace(plan.effective_geometry, runtime_energy=effective.runtime_energy)
                              if plan.native_records else plan.effective_geometry)
        if (
            runtime_owner.execution_record is None
            or effective.fingerprint != expected_effective.fingerprint
            or effective.to_provenance() != expected_effective.to_provenance()
        ):
            raise StitchOperationRefused(
                "XU_EFFECTIVE_GEOMETRY_MISMATCH",
                "effective XU geometry differs from the frozen operation plan",
            )
        if plan.native_records:
            plan = replace(plan, effective_geometry=effective)
        provenance = _xu_provenance(
            source,
            output,
            plan,
            manifest,
            observations,
            energy_selector,
            preparation=preparation,
        )
        # a native plan's request is the native one, below
        module = None if plan.native_records else xu_stitch_module_request(
            source,
            output,
            plan.fingerprint,
            module_provenance_digest(ModuleKind.STITCH, provenance),
        )
    if plan.native_records:
        native_mask(plan)  # Admit mask orientation/shape before any detector read.
        module = _native_stitch_module_request(source, output, plan, manifest, provenance)
    canonical = module_artifact_request(module, provenance).provenance_json
    request = StitchOperationRequest(
        module,
        plan,
        manifest,
        canonical,
        _PREPARED_REQUEST_FACTORY,
    )
    if "members" in preparation:
        object.__setattr__(request, "_preview_members", tuple(preparation["members"]))
    return request


class _SelectedStitchSource(BaseFrameSource):
    """One member of a grouped Stitch: its selected frames. ``suppress``: a column its frames' metadata never show
    (NORMALIZATION-TRANSM-1229: under a plan naming the transmission column, a member that does not record it, so a
    scan-start motor of that name never reads as its transmission); None shows them all."""

    def __init__(self, source, labels, suppress=None):
        super().__init__(name=source.name, frame_indices=labels, capabilities=source.capabilities)
        self._source = source
        self._suppress = suppress

    def load_frame(self, index): return self._source.load_frame(index)
    def load_native_frame(self, index):
        return getattr(self._source, "load_native_frame", self._source.load_frame)(index)
    def load_point_frame(self, index, conditioning=None, saturation=None):
        from xrd_tools.integrate.stitch_conditioning import conditioned_stitch_frame
        return conditioned_stitch_frame(self._source, index, conditioning, saturation)
    @property
    def load_point_statistics(self):
        # CompositeFrameSource must reopen a grouped point's operands for variance and exposure as well as signal.
        return getattr(self._source, "load_point_statistics", None)

    def metadata_for(self, index):
        metadata = self._source.metadata_for(index)
        if self._suppress is None or self._suppress not in metadata:
            return metadata
        return {key: value for key, value in metadata.items() if key != self._suppress}

    def frame_for(self, index):
        frame = self._source.frame_for(index)
        if self._suppress is None or self._suppress not in frame.metadata:
            return frame
        return replace(frame, metadata={key: value for key, value in frame.metadata.items() if key != self._suppress})

    @property
    def motors(self):
        rows = [self.metadata_for(index) for index in self.frame_indices]
        keys = set.intersection(*(set(row) for row in rows)) if rows else set()
        return {key: np.asarray([row[key] for row in rows]) for key in keys
                if all(not isinstance(row[key], Mapping) for row in rows)}


def _transmission_suppression(request) -> tuple[str | None, ...] | None:
    """NORMALIZATION-TRANSM-1229, for a group under a plan naming the transmission column: each member's column to
    hide (None for a member that records it), from the member's bound record, whose contributions hold the column
    exactly when it used it. None: nothing to hide (no such column, or one member, which records it by construction:
    a preparation strips the column from an output none of whose members records it)."""
    foil = request.plan.foil_normalization
    if (foil is None or foil.transmission_selector is None
            or type(request.manifest) is not StitchGroupManifestReceipt):
        return None
    key = (foil.transmission_selector.name, foil.transmission_selector.occurrence)
    return tuple(None if any((name, occurrence) == key for contribution in member.contributions[:1]
                             for name, occurrence, _value in contribution.values)
                 else key[0] for member in request.manifest.members)


def stitch_transmission_members(request) -> tuple[tuple[str, str, bool, str], ...]:
    """One output's members for the status's phrase (``corrections.normalization.transmission_phrase``), under a
    foil choice (NORMALIZATION-TRANSM-1229): each one's ``(source path, words, recorded, foil column)``, recorded
    when its bound record holds the transmission column, so when it was divided by it. () under Monitor and None."""
    from xrd_tools.corrections.normalization import entry_words, scan_words
    foil = request.plan.foil_normalization
    if foil is None:
        return ()
    manifest = request.manifest
    members = manifest.members if type(manifest) is StitchGroupManifestReceipt else (manifest,)
    key = None if foil.transmission_selector is None else (
        foil.transmission_selector.name, foil.transmission_selector.occurrence)
    return tuple((
        str(Path(member.project_root) / member.source_relative_path),
        scan_words(member.source_scan) if member.source_scan else entry_words(member.source_entry)
        if member.source_entry else Path(member.source_relative_path).name,
        key is not None and any((name, occurrence) == key for contribution in member.contributions[:1]
                                for name, occurrence, _value in contribution.values),
        foil.foil_selector.name) for member in members)


@contextmanager
def _requalified_stitch_source_for(request, *, cancel_token=None):
    """The request's runtime source, its members showing only what they recorded."""
    with _requalified_stitch_source(request.module.source, cancel_token=cancel_token,
                                    suppress=_transmission_suppression(request)) as source:
        yield source


@contextmanager
def _requalified_stitch_source(source, *, cancel_token=None, suppress=None):
    with ExitStack() as stack:
        opened = [stack.enter_context(requalified_analysis_source(member.analysis, cancel_token=cancel_token))
                  for member in _source_members(source)]
        if type(source) is ModuleSourceGroupReceipt:
            hidden = (None,) * len(source.members) if suppress is None else suppress
            yield CompositeFrameSource([_SelectedStitchSource(item, member.selected_labels, column)
                                        for item, member, column in zip(opened, source.members, hidden,
                                                                        strict=True)])
        else:
            yield opened[0]


class _OrientedSource(BaseFrameSource):
    def __init__(
        self,
        source,
        orientation: ImageOrientation,
        max_frame_bytes: int,
    ):
        super().__init__(
            name=getattr(source, "name", type(source).__name__),
            frame_indices=source.frame_indices,
            spec=getattr(source, "spec", None),
            capabilities=source.capabilities,
        )
        self._source = source
        self._orientation = orientation
        self._max_frame_bytes = max_frame_bytes

    @property
    def motors(self):
        return getattr(self._source, "motors", {})

    def load_frame(self, index: int) -> np.ndarray:
        image = np.asarray(self._source.load_frame(index))
        if image.nbytes > self._max_frame_bytes:
            raise MemoryError(
                f"Stitch frame requires {image.nbytes} bytes, exceeding "
                f"max_frame_bytes={self._max_frame_bytes}"
            )
        # run_stitch consumes float64 frames.  Convert here exactly once and
        # enforce the envelope against the representation used by pyFAI, not
        # merely the smaller on-disk integer dtype.
        oriented = np.asarray(
            self._orientation.apply(image),
            dtype=np.float64,
            order="C",
        )
        if oriented.nbytes > self._max_frame_bytes:
            raise MemoryError(
                f"float64 oriented Stitch frame requires {oriented.nbytes} bytes, exceeding "
                f"max_frame_bytes={self._max_frame_bytes}"
            )
        return oriented

    def metadata_for(self, index: int) -> Mapping[str, object]:
        return self._source.metadata_for(index)

    def load_native_frame(self, index: int) -> np.ndarray:
        image = getattr(self._source, "load_native_frame", self._source.load_frame)(index)
        if image.size * 8 > self._max_frame_bytes:
            raise MemoryError("oriented float64 frame exceeds max_frame_bytes")
        return self._orientation.apply(image)

    def load_point_frame(self, index, conditioning=None, saturation=None):
        from xrd_tools.integrate.stitch_conditioning import conditioned_stitch_frame
        image = conditioned_stitch_frame(self._source, index, conditioning, saturation)
        if image.nbytes > self._max_frame_bytes:
            raise MemoryError("oriented float64 frame exceeds max_frame_bytes")
        return self._orientation.apply(image)

    def frame_for(self, index: int):
        """The frame, a grouped point's statistics oriented as its frames are (they are the image run_stitch takes):
        combined, then turned with their Poisson variance, as ``load_point_frame`` turns a point's frame."""
        frame = self._source.frame_for(index)
        loader = frame.point_statistics_loader
        if loader is None or self._orientation.is_identity:
            return frame
        orientation = self._orientation

        def turned(array):
            return None if array is None else np.ascontiguousarray(orientation.apply(array))

        def statistics(label=index, conditioning=None, saturation=None, *, poisson=False):
            result = loader(label, conditioning, saturation, poisson=poisson)
            return replace(result, signal=turned(result.signal), variance=turned(result.variance))

        return replace(frame, point_statistics_loader=statistics)


def _runtime_geometry(receipt: StitchGeometryReceipt, raw: bytes, *, metadata_energy_eV=None):
    request = receipt.request
    orientation = ImageOrientation(rotation=request.image_rotation, flip_horizontal=request.image_flip)
    if request.kind is StitchGeometryKind.PYFAI_GONIOMETER_JSON:
        base = Diffractometer.psic()
        diffractometer = Diffractometer.from_pyfai_goniometer(
            _json_mapping(raw),
            source_motors=dict(request.source_motors),
            base=base,
            image_orientation=orientation,
        )
    else:
        from xrd_tools.integrate.calibration import load_detector_calibration

        calibration = load_detector_calibration(receipt.resolved_path, data=raw)
        calibration = replace(calibration, image_orientation=orientation)
        motors = dict(request.source_motors)
        references = dict(request.reference_motor_positions)
        base = Diffractometer.psic(del_=motors.get("del", "del"), nu=motors.get("nu", "nu"))
        base = replace(  # a single arm's unmapped circle is held at zero
            base,
            rot1=(AngleMapping(source_motor=motors["nu"], offset=-references["nu"])
                  if "nu" in motors else AngleMapping()),
            rot2=(AngleMapping(source_motor=motors["del"], offset=-references["del"])
                  if "del" in motors else AngleMapping()),
        )
        diffractometer = replace(base, calibration=calibration)
    if metadata_energy_eV is not None:
        from xrd_tools.core.energy import resolve_acquisition_energy, calibration_recorded_energy_eV
        recorded = (calibration_recorded_energy_eV(_json_mapping(raw))
                    if request.kind is StitchGeometryKind.PYFAI_GONIOMETER_JSON else None)
        calibration = diffractometer.calibration
        energy = resolve_acquisition_energy(calibration.poni.wavelength, (metadata_energy_eV,),
                                            fitted_source_energy_eV=recorded)
        diffractometer = replace(diffractometer, calibration=replace(calibration,
            poni=replace(calibration.poni, wavelength=energy['wavelength_m'])))
    return diffractometer, orientation


def _detector_mask(diffractometer) -> np.ndarray | None:
    from xrd_tools.integrate.calibration import detector_calibration_to_integrator

    detector = detector_calibration_to_integrator(diffractometer.calibration).detector
    if detector is None or not hasattr(detector, "calc_mask"):
        return None
    value = detector.calc_mask()
    if value is None and getattr(diffractometer.calibration, "turned_from", None) is not None:
        value = detector.mask  # a quarter-turned model's gaps, which its generic detector holds (AUD-9 item 8)
    if value is None:
        return None
    mask = np.ascontiguousarray(np.asarray(value, dtype=bool))
    mask.setflags(write=False)
    return mask


def _sample_positioned(plan: StitchOperationPlan, diffractometer):
    """Apply the plan's sample position to a stacked arm's calibrated sample offset."""
    arm = getattr(diffractometer, "stacked_arm", None)
    if plan.sample_position == "rotation_axis" and arm is not None and arm.has_sample_offset:
        return replace(diffractometer, stacked_arm=arm.without_sample_offset())
    return diffractometer


def _runtime_plan(plan: StitchOperationPlan, diffractometer, saturation=None) -> StitchPlan:
    diffractometer = _sample_positioned(plan, diffractometer)
    mask = _detector_mask(diffractometer) if plan.use_detector_mask else None
    external = native_mask(plan)
    if external is not None:
        mask = external if mask is None else np.logical_or(mask, external)
    return StitchPlan(
        corrections=CorrectionStack(solid_angle=plan.correct_solid_angle,
                                    polarization_factor=plan.polarization_factor),
        error_model=plan.error_model,
        dark=native_detector_image(plan, plan._dark_receipt),
        flat=native_detector_image(plan, plan._flat_receipt),
        flat_min_fraction=plan.flat_min_fraction,
        diffractometer=diffractometer,
        backend=plan.backend,
        mode=plan.mode,
        npt_1d=plan.npt_1d,
        npt_rad_2d=plan.npt_rad_2d,
        npt_azim_2d=plan.npt_azim_2d,
        unit=plan.unit,
        method=plan.method,
        radial_range=plan.radial_range,
        azimuth_range=plan.azimuth_range,
        azimuth_range_1d=plan.azimuth_range_1d,
        monitor_key=(
            None if plan.monitor_selector is None else plan.monitor_selector.name
        ),
        **_foil_backend_kwargs(plan),
        mask=mask,
        conditioning=plan.conditioning,
        saturation=saturation,
        max_eager_bytes=None,
        streaming_multigeometry=True,
        stitch_gi=plan.gi,
        # the optics take the frozen acquisition energy, never the (possibly fitted) projection wavelength's
        optics_energy_eV=plan.metadata_energy_eV,
        # a native Stitch 2D is an Int 2D record: I(q) beside the map, each on its own axis
        stitch_profile=plan.native_records and plan.mode == "2d",
        **({} if not (plan.native_records and plan.mode == "2d") else dict(
            map_unit=plan.map_unit, map_radial_range=plan.map_radial_range)),
    )


def stitch_contributor_raw_preview(payload, raw, frame_index, *, scan=None, source_root=None):
    """Apply the saved member's detector-value policy to display pixels only.

    Scientific readers retain native values. Thumbnails and legacy artifacts
    without a recorded conditioning policy are left unchanged.
    """
    from xrd_tools.io.nexus_record import frame_record_key
    from xrd_tools.integrate.stitch_conditioning import condition_stitch_frame

    if raw is None:
        return None
    hot = _recorded_bad_pixels(payload, frame_index, scan)
    provenance = json.loads(payload.provenance_json)
    saved = provenance.get("plan", {}).get("conditioning")
    if not saved or saved["mode"] == "off":
        return _without_recorded_pixels(raw, hot)
    policy = StitchConditioning(**saved)
    row = next(item for item in payload.contributing_frames
               if item["key"] == frame_record_key(scan, frame_index))
    saturation = None
    if policy.saturation is not None:
        manifest = provenance["source"]["input_manifest"]
        members = manifest.get("members", (manifest,))
        member_index = next(i for i, item in enumerate(members)
            if item["source"]["module_source_fingerprint"] == row["identity"]["source_id"])
        saturation = policy.saturation[member_index]
    if 'point_images' in row:
        from xrd_tools.io.read import _point_raw_frame
        base = json.loads(payload.inspection.frame_manifest_json)['source_base']
        return _without_recorded_pixels(_point_raw_frame(
            payload.inspection.path, (row['point_images'], row['source_constituents']),
            source_base=base, source_root=source_root,
            native_transform=lambda native: condition_stitch_frame(native, policy, saturation)), hot)
    return _without_recorded_pixels(condition_stitch_frame(raw, policy, saturation), hot)


def _recorded_bad_pixels(payload, frame_index, scan=None):
    """A saved frame's scan hot and dead pixels (HOT-PIXEL-MASK-1229), [row, column] pairs, which the result lists once
    a scan, by the source of its frames; None when the Run masked none in it (or saved none, before 1.2.29)."""
    from xrd_tools.io.nexus_record import frame_record_key
    text = payload.inspection.frame_manifest_json
    if text is None:
        return None
    saved = json.loads(text)
    key = frame_record_key(scan, frame_index)
    row = next((item for item in saved["records"] if item["key"] == key), None)
    return None if row is None else saved.get("bad_pixels", {}).get(row["identity"]["source_id"])


def _without_recorded_pixels(image, pixels):
    if not pixels or image is None:
        return image
    image = np.array(image, dtype=float, copy=True)
    rows, columns = np.asarray(pixels, dtype=np.intp).T
    image[rows, columns] = np.nan
    return image


def read_stitch_contributor_view(payload, frame_index, *, scan=None, source_root=None, cancel_token=None):
    """Reduce one saved contributor without publishing or consulting editable operator intent.

    The existing raw/metadata readers bind originals to the artifact's receipts. Group screening is
    retained as annotation; a one-frame inspection never reinterprets the group's admission verdict.
    """
    from xrd_tools.analysis.stitch_metadata import read_stitch_metadata
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.core.frame_view import FrameView
    from xrd_tools.io.frame_view import read_contributing_frame_view
    from xrd_tools.io.nexus_record import frame_record_key
    from xrd_tools.io.read import resolve_source_master
    from xrd_tools.sources.memory import MemoryFrameSource
    from xrd_tools.analysis.xu_stitch_calibration import XuStitchCalibrationInput, capture_xu_stitch_calibration

    def cancelled():
        if cancel_token is not None and cancel_token.is_set():
            raise StitchCancelled("contributor inspection cancelled")

    cancelled()
    text = payload.inspection.frame_manifest_json
    saved_frames = {} if text is None else json.loads(text)
    key = frame_record_key(scan, frame_index)
    row = next(item for item in saved_frames.get("records", ()) if item["key"] == key)
    source_id = row["identity"]["source_id"]
    base = saved_frames["source_base"]
    pixels = saved_frames.get("bad_pixels", {}).get(source_id)
    # Keep only this contributor's facts while nested readers decode the manifest.
    del saved_frames
    provenance = json.loads(payload.provenance_json)
    saved = provenance["plan"]
    if saved["mode"] != "2d":
        raise ValueError("Contributor cake unavailable: this Stitch1D result has no frozen 2D inspection settings")
    if not saved.get("native_records"):
        raise ValueError("Frozen contributor settings unavailable; stitch this result again")
    gi = StitchGI.from_provenance(saved["gi"]) if saved.get("gi") is not None else None
    _refuse_held_gi_refraction(gi)
    manifest = provenance["source"]["input_manifest"]
    members = manifest.get("members", (manifest,))
    member_index = next(i for i, item in enumerate(members)
        if item["source"]["module_source_fingerprint"] == source_id)
    contribution = next(item for item in members[member_index]["contributions"] if item["label"] == frame_index)
    tables = read_stitch_metadata(payload, source_root=source_root, cancel_token=cancel_token, source_id=source_id)
    cancelled()
    if not tables or tables[0].table.disposition is not AnalysisDisposition.COMPLETED:
        raise ValueError("Source metadata unavailable or changed: " + (tables[0].table.code if tables else "missing"))
    metadata = {item["name"]: item["value"] for item in contribution["values"]}

    def resolve(relative):
        path = resolve_source_master(relative, scan_file=payload.inspection.path, source_base=base, source_root=source_root)
        if path is None:
            raise ValueError(f"Frozen input unavailable: {relative}")
        return str(path)

    def selector(value):
        return None if value is None else MetadataColumnSelector(value["name"], value["occurrence"])

    backend = saved["backend"]
    corrections = saved.get("corrections", {})
    common = {name: saved[name] for name in ("mode", "npt_1d", "unit", "max_frame_bytes")}
    energy = saved.get("energy_selection") or {}
    # Replay the acquisition energy; the geometry owner applies the fitted offset to the mapping wavelength.
    metadata_energy_eV = energy["source_energy_eV"] if energy.get("source") == "metadata" else None
    common["metadata_energy_eV"] = metadata_energy_eV
    for name in ("radial_range", "azimuth_range_1d"):
        common[name] = None if saved.get(name) is None else tuple(saved[name])
    map_values = saved["map"] if backend == "xu_hist" else saved
    if not {"npt_rad_2d", "npt_azim_2d", "azimuth_range",
            "unit" if backend == "xu_hist" else "map_unit",
            "radial_range" if backend == "xu_hist" else "map_radial_range"} <= map_values.keys():
        raise ValueError("Frozen 2D contributor settings unavailable; stitch this result again")
    common.update(npt_rad_2d=map_values["npt_rad_2d"], npt_azim_2d=map_values["npt_azim_2d"],
                  azimuth_range=None if map_values["azimuth_range"] is None else tuple(map_values["azimuth_range"]),
                  map_unit=map_values["unit" if backend == "xu_hist" else "map_unit"],
                  map_radial_range=None if map_values["radial_range" if backend == "xu_hist" else "map_radial_range"] is None
                  else tuple(map_values["radial_range" if backend == "xu_hist" else "map_radial_range"]),
                  native_records=True, conditioning=StitchConditioning(**saved["conditioning"]),
                  monitor_selector=selector(saved["monitor_selector"]), polarization_factor=corrections.get("polarization_factor"))
    for role in ("mask", "dark", "flat"):
        asset = saved.get("mask") if role == "mask" else corrections.get(role)
        common[f"{role}_path"] = None if asset is None else resolve(asset["relative_path"])
    flat = corrections.get("flat")
    common["flat_min_fraction"] = DEFAULT_MIN_FLAT_FRACTION if flat is None else flat.get("min_fraction", DEFAULT_MIN_FLAT_FRACTION)
    if saved.get("foil_normalization") is not None:
        foil = saved["foil_normalization"]
        common["foil_normalization"] = StitchFoilNormalization(selector(foil["foil_selector"]),
            tuple(foil["absorption_lengths"]), selector(foil["exposure_selector"]),
            # the column its scans' transmission came from, only when its plan named one (NORMALIZATION-TRANSM-1229)
            **({} if foil.get("transmission_selector") is None
               else {"transmission_selector": selector(foil["transmission_selector"])}))
    if gi is not None:
        common["gi"] = gi
    if backend == "multigeometry":
        geometry = provenance["geometry"]
        orientation = geometry["image_orientation"]
        receipt = capture_stitch_geometry(StitchGeometryInput(resolve(geometry["relative_path"]),
            StitchGeometryKind(geometry["kind"]), geometry["sha256"],
            tuple(tuple(item) for item in geometry["source_motors"]),
            tuple(tuple(item) for item in geometry["reference_motor_positions"]), orientation["rotation"],
            geometry["base_preset"], orientation.get("flip_horizontal", False)))
        plan = StitchOperationPlan(receipt, **common, method=saved["method"], sample_position=saved["sample_position"],
            use_detector_mask=saved["use_detector_mask"], correct_solid_angle=corrections["solid_angle"],
            error_model=corrections["error_model"])
        diffractometer, _ = _runtime_geometry(receipt, receipt.content, metadata_energy_eV=metadata_energy_eV)
        effective_calibration = None
        if receipt.request.kind is StitchGeometryKind.PONI:
            from xrd_tools.integrate.calibration import detector_calibration_projection

            effective_calibration = detector_calibration_projection(diffractometer.calibration)
        if effective_calibration != geometry.get("effective_calibration"):
            raise ValueError("Frozen effective calibration changed since stitching")
    elif backend == "xu_hist":
        asset = provenance["asset"]
        receipt = capture_xu_stitch_calibration(XuStitchCalibrationInput(resolve(asset["lexical_relative_path"])),
                                             project_root=source_root or base)
        if receipt.raw_sha256 != asset["raw_sha256"]:
            raise ValueError("Frozen calibration changed since stitching")
        with xu_runtime_session() as session:
            effective = resolve_xu_stitch_effective_geometry(
                receipt, session, metadata_energy_eV=metadata_energy_eV).projection
        if effective.fingerprint != saved["effective_geometry_fingerprint"]:
            raise ValueError("Frozen effective geometry changed since stitching")
        plan = XuStitchOperationPlan(receipt, effective, **common, allow_extrapolation=saved.get("allow_extrapolation", False))
    else:
        raise ValueError("Frozen contributor backend unavailable")
    for role in ("mask", "dark", "flat"):
        original = saved.get("mask") if role == "mask" else corrections.get(role)
        captured = getattr(plan, f"_{role}_receipt")
        if original is not None and (captured.sha256 != original["sha256"]
                or captured.revision[3:5] != tuple(original["revision"][3:5])):
            raise ValueError(f"Frozen {role} changed since stitching")
    cancelled()
    view = read_contributing_frame_view(payload.inspection.path, frame_index, scan=scan, source_root=source_root,
                                        full_raw=True, artifact_payload=payload)
    if view.raw is None:
        raise ValueError(view.extra.get("raw_unavailable_reason", "raw source unavailable"))
    _wavelength, _shape, _orientation = geometry_facts(plan)
    raw = view.raw
    recorded = (saved["conditioning"].get("saturation") or [None] * len(members))[member_index]
    saturation = None if recorded is None else {0: recorded}
    frame = ScanFrame(0, image=raw, metadata=metadata)
    if 'point_images' in row:
        from xrd_tools.io.read import _point_raw_frame
        from xrd_tools.sources.point_images import PointImageResult
        from xrd_tools.integrate.stitch_conditioning import condition_stitch_frame
        frame.metadata = {**metadata, 'point_images': row['point_images']}
        def statistics(index=0, conditioning=None, saturation=None, *, poisson=False):  # xu_hist passes no index
            cancelled()
            result = _point_raw_frame(payload.inspection.path, (row['point_images'], row['source_constituents']),
                source_base=base, source_root=source_root, poisson=poisson,
                native_transform=lambda native: condition_stitch_frame(native, conditioning, saturation))
            if not poisson:
                result = PointImageResult(result, None, 0. if row['point_images']['operation'] == 'difference' else 1.)
            return result
        frame.point_statistics_loader = statistics
    source = MemoryFrameSource([frame])
    hot = None if not pixels else {0: np.ravel_multi_index(tuple(np.asarray(pixels, dtype=np.intp).T), raw.shape)}
    if backend == "multigeometry":
        result = run_stitch(replace(_runtime_plan(plan, diffractometer, saturation), bad_pixels=hot), source,
                            frame_indices=(0,), cancel_token=cancel_token, collect_frame_records=False)
        one, two = (result.payload, None) if plan.mode == "1d" else (result.profile[0], result.payload)
    else:
        result = run_xu_hist_stitch_1d(receipt, source, frame_indices=(0,), npt=plan.npt_1d,
            monitor_key=None if plan.monitor_selector is None else plan.monitor_selector.name,
            **_foil_backend_kwargs(plan), max_frame_bytes=plan.max_frame_bytes, unit=plan.unit,
            radial_range=plan.radial_range, conditioning=plan.conditioning, saturation=saturation, bad_pixels=hot,
            mask=native_mask(plan),
            polarization_factor=plan.polarization_factor, dark=native_detector_image(plan, plan._dark_receipt),
            flat=native_detector_image(plan, plan._flat_receipt), flat_min_fraction=plan.flat_min_fraction,
            cancel_token=cancel_token, gi=plan.gi, map_grid=None if plan.mode == "1d" else _xu_map_grid(plan),
            map_unit=plan.map_unit, map_radial_range=plan.map_radial_range, azimuth_range_1d=plan.azimuth_range_1d,
            allow_extrapolation=plan.allow_extrapolation, metadata_energy_eV=metadata_energy_eV)
        one, two = result.payload, None if result.map is None else result.map[0]
    cancelled()
    _revalidate_geometry(receipt) if backend == "multigeometry" else revalidate_xu_stitch_calibration(receipt)
    for role in ("mask", "dark", "flat"):
        revalidate_mask(getattr(plan, f"_{role}_receipt")) if role == "mask" else native_detector_image(plan, getattr(plan, f"_{role}_receipt"))
    preview = stitch_contributor_raw_preview(payload, raw, frame_index, scan=scan, source_root=source_root)
    return FrameView.from_results(label=frame_index, result_1d=one, result_2d=two, raw=preview,
        metadata_raw=metadata, source_path=view.source_path, source_frame_index=view.source_frame_index,
        extra={"wavelength_m": _wavelength * 1e-10, "saved_screen": row.get("screen"), "saved_excluded": row.get("excluded", False)})


@dataclass(eq=False, frozen=True, slots=True)
class StitchOperationResult:
    request: StitchOperationRequest
    terminal: ModuleTerminalResult
    payload: AnalysisArtifactPayload | None = None
    #: dropped-frame screening summary (policy, excluded/empty/partial labels)
    frame_screen: Mapping[str, object] | None = None
    #: the Run's angular support of the native radial profile (union of included contributors), or None
    angular_support: Any = None
    #: HOT-PIXEL-MASK-1229: the pixels masked as hot or dead in any scan, as (x, y) in the oriented frame (column, row)
    bad_pixels: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        committed = self.terminal.disposition is ModuleDisposition.COMMITTED
        if (
            type(self.request) is not StitchOperationRequest
            or type(self.terminal) is not ModuleTerminalResult
            or self.terminal.request is not self.request.module
            or committed != (type(self.payload) is AnalysisArtifactPayload)
            or (
                committed
                and self.payload.inspection.result_fingerprint
                != self.terminal.commit.result_fingerprint
            )
            or (
                committed
                and not self.payload.inspection.has_stitch_diagnostics
            )
        ):
            raise TypeError("stitch operation result is invalid")


def _screen_row_motor(plan) -> str:
    """The scan motor whose value is a frame's screening row: psic's outer circle (nu), when
    the calibration moves both detector circles — read from its geometry as bound to the
    scan, never from how its positions are spelled. A single arm is one row ('')."""
    if type(plan) is XuStitchOperationPlan:  # the asset's keys are del and nu themselves
        motors = plan.calibration.projection.value["acquisition"]["source_motors"]
        return str(motors.get("nu") or "") if motors.get("del") else ""
    diffractometer, _orientation = _runtime_geometry(plan.geometry, plan.geometry.content)
    arm = diffractometer.stacked_arm
    if arm is not None:
        return arm.nu_motor if arm.nu_motor and arm.del_motor else ""
    # independent mappings (a goniometer JSON, or PONI + offsets), as psic's: rot1 follows
    # nu, rot2 follows del
    rot1, rot2 = diffractometer.rot1, diffractometer.rot2
    return rot1.source_motor if rot1.is_active and rot2.is_active else ""


def _frame_screen_rows(request: StitchOperationRequest) -> tuple[float, ...]:
    """Each selected frame's outer-circle (nu) value: its dropped-frame screening row. A
    single arm (one circle held at zero) is one row, whichever circle moves."""
    name = _screen_row_motor(request.plan)
    manifest = request.manifest
    values = {item.label: {(n, o): v for n, o, v in item.values}
              for item in manifest.contributions}
    # A group's members are separate scans; never compare frames across them.
    members = ({item.label: member for item, (member, _label)
                in zip(manifest.contributions, manifest.member_frames, strict=True)}
               if type(manifest) is StitchGroupManifestReceipt else {})
    return tuple((members.get(label, 0),
                  round(float(values[label].get((name, 0), 0.0)), 6) if name else 0.0)
                 for label in request.module.source.selected_labels)


def _protected_stitch_inputs(request: StitchOperationRequest) -> tuple[Path, ...]:
    root = Path(request.manifest.project_root)
    inputs = [root / request.manifest.source_relative_path]
    inputs.extend(root / item.relative_path for item in request.manifest.files)
    receipts = (request.plan._mask_receipt, getattr(request.plan, "_dark_receipt", None),
                getattr(request.plan, "_flat_receipt", None))
    for receipt in receipts:
        if receipt is not None:
            inputs.extend((Path(receipt.lexical_path), Path(receipt.resolved_path)))
    if type(request.plan) is XuStitchOperationPlan:
        geometry = request.plan.calibration
        inputs.extend((
            root / geometry.lexical_relative_path,
            root / geometry.resolved_relative_path,
        ))
    else:
        geometry = request.plan.geometry
        inputs.extend((Path(geometry.lexical_path), Path(geometry.resolved_path)))
    return tuple(dict.fromkeys(inputs))


def _record_frame_screen(records, verdicts, summary, source):
    """Stamp each captured frame record with its dropped-frame verdict.

    Verdicts join on stream position, which is the record's contribution index;
    grouped sources repeat frame labels across members.
    """
    bypassed = [verdict.label for verdict in verdicts
                if source.metadata_for(verdict.label).get("point_images", {}).get("operation") == "difference"]
    if bypassed:
        summary["positive_total_screening_bypassed_labels"] = bypassed
        if len(bypassed) == len(verdicts):
            summary["positive_total_screening"] = False
    if not records:
        return
    by_position = {verdict.position: verdict for verdict in verdicts}
    if sorted(by_position) != list(range(len(records))):
        raise StitchOperationRefused("FRAME_SCREEN_VERDICT_MISMATCH",
                                     "frame check verdicts differ from the captured frames")
    bypassed = set(bypassed)
    for record in records:
        verdict = by_position[record["identity"]["contribution_index"]]
        record["screen"], record["excluded"] = verdict.status, verdict.excluded
        if verdict.label in bypassed:
            record["positive_total_screening"] = False


def _scan_bad_pixels(request, signal, cancelled, progress):
    """HOT-PIXEL-MASK-1229: each scan's hot and dead pixels (``xrd_tools.corrections.hot_pixels``), found once from
    its first Unchanged frames as the kernel reads them (``signal``), before any is integrated, and masked in all of
    its frames (the maintainer, 2026-12-04: "Compute once from the first N frames"). Returns (flat indices by frame
    label, one array a scan, the frame shape), or (None, None) when the plan masks none or no scan has any; refuses
    when the saved frame records could not hold them (``_refuse_unsaveable_bad_pixels``)."""
    policy = request.plan.bad_pixels
    if not policy.active:
        return None, None
    from xrd_tools.io.analysis_stitch_auxiliary import check_saved_bad_pixel_count

    gaps = native_gap_mask(request.plan)  # the calibrated detector's, which the Run leaves out: no one's neighbour
    found, scans, shape, done = {}, [], None, 0
    for labels, points in label_scans(request):
        scan_policy = policy.for_points(points)  # a scan of Difference points: its hot pixels only
        if not scan_policy.active:
            continue
        evidence = scan_policy.evidence(invalid=gaps)
        for label in labels[:scan_policy.unchanged_frames]:
            cancelled()
            frame = signal(label)
            shape = frame.shape
            evidence.add(frame)
            frame = None
            done += 1
            progress(done)
        mask = evidence.mask()
        evidence = None
        count = 0 if mask is None else int(np.count_nonzero(mask))
        if count:
            try:
                check_saved_bad_pixel_count(count)  # before its pairs are made (Codex review 2, finding 4)
            except ValueError as error:
                raise _bad_pixels_too_many(error) from None
            pixels = np.flatnonzero(mask)
            scans.append((pixels, labels))
            found.update(dict.fromkeys(labels, pixels))
    if not found:
        return None, None
    _refuse_unsaveable_bad_pixels(request, scans, shape)
    return found, shape


def _refuse_unsaveable_bad_pixels(request, scans, shape):
    """Codex review 1, finding 3: refuse, before any frame is integrated, scans' hot and dead pixels that the result's
    saved frame records could not hold (``analysis_stitch_auxiliary.frame_records_bound``), rather than integrate every
    frame and then fail to save. ``scans``: each scan's flat indices and its frame labels. The result lists each scan's
    pairs once, by the source of its frames (a group's members have distinct sources)."""
    from xrd_tools.io.analysis_stitch_auxiliary import frame_records_bound

    members = native_frame_members(request)  # in the order of the selected labels
    position = {label: index for index, label in enumerate(request.module.source.selected_labels)}
    saved = ((members[position[labels[0]]]["identity"]["source_id"],
              np.column_stack(np.unravel_index(pixels, shape)).tolist()) for pixels, labels in scans)
    try:
        frame_records_bound(members, saved, source_base=request.manifest.project_root)
    except ValueError as error:
        raise _bad_pixels_too_many(error) from None


def _bad_pixels_too_many(error):
    return StitchOperationRefused("BAD_PIXELS_TOO_MANY", f"{error}; raise the Hot-pixel cutoff or Unchanged "
                                  "frames, or turn off Mask hot pixels and Mask dead pixels")


def _record_bad_pixels(records, labels, hot, shape):
    """Stamp each captured frame record with its scan's hot and dead pixels as [row, column] pairs (the frames' as
    the kernel read them), so its saved contributor view leaves them out too; return every masked (x, y). A scan's
    records share one list, which the writer saves once, by the source of its frames
    (``analysis_contributing_frames_manifest``), and the summary unites each scan's pixels once (``_scan_bad_pixels``
    finds one array a scan), so neither grows with its frames (Codex review 1, finding 3)."""
    if hot is None:
        return ()
    scans = {id(pixels): pixels for pixels in hot.values()}
    pairs = {key: np.column_stack(np.unravel_index(pixels, shape)).tolist() for key, pixels in scans.items()}
    for record in records:
        pixels = hot.get(labels[record["identity"]["contribution_index"]])
        if pixels is not None:
            record["bad_pixels"] = pairs[id(pixels)]
    union = np.unique(np.concatenate(tuple(scans.values())))
    rows, columns = np.unravel_index(union, shape)
    return tuple(sorted((int(column), int(row)) for row, column in zip(rows, columns)))


def _native_artifact_args(request, records):
    if not request.plan.native_records:
        return {}
    if len(records) != len(request.module.source.selected_labels):
        raise StitchOperationRefused("FRAME_RECORD_COUNT_MISMATCH")
    return {"wavelength_A": request.provenance["wavelength_A"],
            "frame_records": records, "source_base": request.manifest.project_root}


def _gi_cuts(plan, cuts):
    """A GI Stitch 1D's cuts as the projection takes them, in the plan's order (() without GI)."""
    if len(cuts) != (0 if plan.gi is None else len(plan.gi.cuts)):
        raise AnalysisArtifactProjectionInvalid("the science returned other GI cuts than the plan's")
    return tuple((mode, cut.unit, cut.radial, cut.intensity, diagnostics.coverage, diagnostics.normalization)
                 for mode, (cut, diagnostics) in zip(() if plan.gi is None else plan.gi.cuts, cuts))


def _gi_map(gi_map):
    """A GI Stitch 2D's q_ip-q_oop map as the projection takes it (None without one)."""
    if gi_map is None:
        return None
    stitched, diagnostics = gi_map
    return (stitched.unit, stitched.azimuthal_unit, stitched.radial, stitched.azimuthal, stitched.intensity,
            diagnostics.coverage, diagnostics.normalization)


def _write_record(entry, target, projection, native_args, angular_support=None) -> None:
    """A Stitch 1D result, or a native Stitch 2D's map and I(q), as an Int record (``stitch_record``),
    from its exact projection, with its primary profile's angular support (outside the fingerprint)."""
    write_stitch_projection(entry, target, projection, frame_records=native_args.get("frame_records"),
                            source_base=native_args.get("source_base"), angular_support=angular_support)


class StitchOperationExecution:
    """One-shot execution owner retained across retryable artifact cleanup."""

    def __init__(self, request: StitchOperationRequest, *, coordinator=None):
        if type(request) is not StitchOperationRequest:
            raise TypeError("Stitch execution requires exact StitchOperationRequest")
        self.request = request
        self.live_accepted = False
        self._live_accept_callback = None
        self.coordinator = coordinator
        self._state = "new"
        self._output: ModuleArtifactOutput | None = None
        self._result: StitchOperationResult | None = None
        self._verification_terminal: ModuleTerminalResult | None = None
        self._execution_attestation_json: str | None = None
        self._execution_attestation_digest: str | None = None
        self._revision = 0
        self._frame_screen = None
        self._bad_pixels = ()
        self._progress_callback: Callable[[ModuleProgress], object] | None = None
        self._support_policy = None
        self._angular_support = None

    def __copy__(self):
        raise TypeError("stitch operation execution is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("stitch operation execution is not copyable")

    @property
    def output_snapshot(self):
        return None if self._output is None else self._output.snapshot

    def _terminal(
        self,
        disposition: ModuleDisposition,
        code: str,
        diagnostic: str = "",
    ) -> StitchOperationResult:
        value = StitchOperationResult(
            self.request,
            ModuleTerminalResult(
                self.request.module,
                disposition,
                code,
                diagnostic=diagnostic,
            ),
        )
        self._result = value
        self._state = "done"
        return value

    def _emit(self, stage: str, completed: int, total: int) -> None:
        callback = self._progress_callback
        if callback is None:
            return
        self._revision += 1
        value = ModuleProgress(
            self.request.module,
            self._revision,
            stage,
            completed,
            total,
        )
        try:
            callback(value)
        except Exception:
            pass

    def _strict_result(
        self,
        terminal: ModuleTerminalResult,
        *,
        total: int,
    ) -> StitchOperationResult:
        if terminal.disposition is not ModuleDisposition.COMMITTED:
            value = StitchOperationResult(self.request, terminal, frame_screen=self._frame_screen,
                                          angular_support=self._angular_support, bad_pixels=self._bad_pixels)
            self._result = value
            self._state = "done"
            return value
        if self._output is None or self._output.snapshot.receipt is None:
            raise StitchOperationVerificationError(
                self, "committed Stitch output has no exact artifact receipt"
            )
        try:
            payload = read_analysis_artifact(
                self.request.module.output.target,
                expected_receipt=self._output.snapshot.receipt,
            )
        except BaseException as error:
            self._verification_terminal = terminal
            self._state = "verification_failed"
            raise StitchOperationVerificationError(
                self, f"strict Stitch reload failed: {_failure_diagnostic(error)}"
            ) from error
        if payload.inspection.result_fingerprint != terminal.commit.result_fingerprint:
            self._verification_terminal = terminal
            self._state = "verification_failed"
            raise StitchOperationVerificationError(
                self, "strict Stitch reload result fingerprint changed"
            )
        if (
            not payload.inspection.has_stitch_diagnostics
            or payload.coverage is None
            or payload.normalization is None
        ):
            self._verification_terminal = terminal
            self._state = "verification_failed"
            raise StitchOperationVerificationError(
                self, "strict Stitch reload omitted coverage or normalization"
            )
        try:
            persisted = json.loads(payload.provenance_json)
            source_provenance = persisted["source"]
            manifest_provenance = source_provenance["input_manifest"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            self._verification_terminal = terminal
            self._state = "verification_failed"
            raise StitchOperationVerificationError(
                self, "strict Stitch provenance is malformed"
            ) from error
        if (
            payload.provenance_json != self.request.provenance_json
            or manifest_provenance != self.request.manifest.to_provenance()
            or source_provenance.get("selected_labels")
            != list(self.request.module.source.selected_labels)
        ):
            self._verification_terminal = terminal
            self._state = "verification_failed"
            raise StitchOperationVerificationError(
                self, "strict Stitch provenance no longer matches its request"
            )
        if type(self.request.plan) is XuStitchOperationPlan:
            if (
                payload.schema_version != (ANALYSIS_SCHEMA_VERSION_XU_STITCH_NATIVE
                    if self.request.plan.native_records else ANALYSIS_SCHEMA_VERSION_XU_STITCH_NEUTRAL)
                or payload.execution_attestation_json
                != self._execution_attestation_json
                or payload.execution_attestation_digest
                != self._execution_attestation_digest
                or terminal.commit.execution_attestation_digest
                != self._execution_attestation_digest
            ):
                self._verification_terminal = terminal
                self._state = "verification_failed"
                raise StitchOperationVerificationError(
                    self,
                    "strict XU Stitch attestation no longer matches execution",
                )
        elif (
            payload.schema_version != (ANALYSIS_SCHEMA_VERSION_STITCH_NATIVE
                if self.request.plan.native_records else ANALYSIS_SCHEMA_VERSION_STITCH_NEUTRAL)
            or payload.execution_attestation_json is not None
            or payload.execution_attestation_digest is not None
            or terminal.commit.execution_attestation_digest is not None
        ):
            self._verification_terminal = terminal
            self._state = "verification_failed"
            raise StitchOperationVerificationError(
                self,
                "strict MultiGeometry Stitch unexpectedly changed artifact version",
            )
        self._emit("reload", total, total)
        value = StitchOperationResult(self.request, terminal, payload, frame_screen=self._frame_screen,
                                      angular_support=self._angular_support, bad_pixels=self._bad_pixels)
        self._result = value
        self._verification_terminal = terminal
        self._state = "done"
        return value

    def _current_live(self, cancel_token, *, readiness=True):
        from xrd_tools.analysis.live_scans import LiveHandoffChanged, require_current_handoff

        if self.request.live_handoff is None:
            return
        try:
            require_current_handoff(self.request.live_handoff,
                cancelled=None if cancel_token is None else cancel_token.is_set, readiness=readiness)
        except InterruptedError as error:
            raise StitchOperationRefused("CANCELLED") from error
        except LiveHandoffChanged as error:
            code = error.code if readiness else "SOURCE_REVISION_CHANGED"
            raise StitchOperationRefused(code, str(error)) from error

    def _accept_live(self, cancel_token):
        self._current_live(cancel_token)
        if self.request.live_handoff is not None:
            from xrd_tools.analysis.live_scans import LiveOutputChanged, require_live_target
            try:
                require_live_target(self.request, allow_created_parent=True)
            except LiveOutputChanged as error:
                raise StitchOperationRefused(error.code, str(error)) from error
            self.live_accepted = True
            if self._live_accept_callback is not None:
                self._live_accept_callback(self.request.live_handoff)

    def _run_xu(
        self,
        *,
        cancel_token: threading.Event | None,
        workers: int = 1,
    ) -> StitchOperationResult:
        plan = self.request.plan
        if type(plan) is not XuStitchOperationPlan:
            raise TypeError("XU execution requires an exact XU Stitch plan")
        labels = self.request.module.source.selected_labels
        total = len(labels) + 4
        self._emit("calibration", 0, total)
        if cancel_token is not None and cancel_token.is_set():
            return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
        provenance = self.request.provenance
        energy_projection = provenance["observations"]["source_energy_selector"]
        energy_key = (
            None
            if energy_projection is None
            else energy_projection["name"]
        )
        try:
            revalidate_xu_stitch_calibration(plan.calibration)
            records, frame_callback = capture_callback(self.request)
            external_mask = native_mask(plan)
            self._emit("calibration", 1, total)
            with _requalified_stitch_source_for(
                self.request,
                cancel_token=cancel_token,
            ) as source:
                if plan.native_records:
                    _wavelength, _shape, orientation = geometry_facts(plan)
                    source = _OrientedSource(source, orientation, plan.max_frame_bytes)

                def science_progress(done: int, _inner_total: int) -> None:
                    self._emit("science", 1 + done, total)

                def cancelled():
                    if cancel_token is not None and cancel_token.is_set():
                        raise XuStitchCancelled("CANCELLED")

                saturation = label_saturation(self.request)
                hot, shape = _scan_bad_pixels(
                    self.request, lambda label: xu_stitch_frame_signal(
                        source, label, plan.conditioning, None if saturation is None else saturation.get(label)),
                    cancelled, lambda done: self._emit("hot-pixels", 1 + done, total))
                screen = FrameScreen(plan.frame_screen, labels, _frame_screen_rows(self.request))
                support = _xu_support_accumulator(self._support_policy)
                self._accept_live(cancel_token)
                scientific = run_xu_hist_stitch_1d(
                    plan.calibration,
                    source,
                    frame_indices=labels,
                    frame_screen=screen,
                    support=support,
                    unit=plan.unit,
                    radial_range=plan.radial_range,
                    conditioning=plan.conditioning,
                    saturation=saturation,
                    bad_pixels=hot,
                    mask=external_mask,
                    frame_record_callback=frame_callback,
                    polarization_factor=plan.polarization_factor,
                    dark=native_detector_image(plan, plan._dark_receipt),
                    flat=native_detector_image(plan, plan._flat_receipt),
                    flat_min_fraction=plan.flat_min_fraction,
                    npt=plan.npt_1d,
                    monitor_key=(
                        None
                        if plan.monitor_selector is None
                        else plan.monitor_selector.name
                    ),
                    **_foil_backend_kwargs(plan),
                    source_energy_key=energy_key,
                    metadata_energy_eV=plan.metadata_energy_eV,
                    max_frame_bytes=plan.max_frame_bytes,
                    cancel_token=cancel_token,
                    progress_callback=science_progress,
                    gi=plan.gi,
                    map_grid=None if plan.mode == "1d" else _xu_map_grid(plan),
                    **({} if plan.mode == "1d" else dict(map_unit=plan.map_unit,
                                                        map_radial_range=plan.map_radial_range)),
                    **({} if plan.azimuth_range_1d is None else dict(azimuth_range_1d=plan.azimuth_range_1d)),
                    workers=workers,
                    allow_extrapolation=plan.allow_extrapolation,
                )
                self._frame_screen = screen.summary()
                _record_frame_screen(records, screen.verdicts, self._frame_screen, source)
                self._bad_pixels = _record_bad_pixels(records, labels, hot, shape)
            self._current_live(cancel_token, readiness=False)
            revalidate_xu_stitch_calibration(plan.calibration)
            revalidate_mask(plan._mask_receipt)
        except XuStitchCancelled:
            return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
        except AnalysisSourceLeaseRefused as error:
            if error.code == "CANCELLED":
                return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
            return self._terminal(ModuleDisposition.REFUSED, error.code, refusal_diagnostic(error))
        except (
            XuRuntimeUnsupported,
            XuStitchCalibrationRefused,
            XuStitchScienceRefused,
            StitchOperationRefused,
        ) as error:
            return self._terminal(ModuleDisposition.REFUSED, error.code, refusal_diagnostic(error))
        except BaseException as error:
            return self._terminal(
                ModuleDisposition.FAILED,
                "SCIENCE_FAILED",
                _failure_diagnostic(error),
            )
        if cancel_token is not None and cancel_token.is_set():
            return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
        expected_observations = {
            name: provenance["observations"][name]
            for name in scientific.observations.to_provenance()
        }
        if (
            scientific.effective_geometry.fingerprint
            != plan.effective_geometry.fingerprint
            or scientific.effective_geometry.to_provenance()
            != plan.effective_geometry.to_provenance()
            or scientific.observations.to_provenance()
            != expected_observations
            or scientific.selected_frame_count != len(labels)
            or scientific.release_check_frame_count != len(labels)
        ):
            return self._terminal(
                ModuleDisposition.REFUSED,
                "XU_EXECUTION_INTENT_MISMATCH",
            )
        payload = scientific.payload
        diagnostics = scientific.diagnostics
        if (scientific.map is None) is not (plan.mode == "1d"):
            return self._terminal(ModuleDisposition.FAILED, "INVALID_SCIENCE_RESULT")
        self._angular_support = _stitch_support(support, payload, plan.radial_range, cancel_token,
                                                policy=self._support_policy)
        try:
            if scientific.map is None:
                result = dict(kind=AnalysisArtifactKind.STITCH_1D, axes=(("q", payload.radial),),
                              axis_units=(("q", payload.unit),), intensity=payload.intensity,
                              sigma=payload.sigma, coverage=diagnostics.coverage,
                              normalization=diagnostics.normalization)
            else:  # the map, and I(q) beside it
                stitched, map_diagnostics = scientific.map
                result = dict(kind=AnalysisArtifactKind.STITCH_2D,
                              axes=(("q", stitched.radial), ("chi", stitched.azimuthal)),
                              axis_units=(("q", stitched.unit), ("chi", stitched.azimuthal_unit)),
                              intensity=stitched.intensity, sigma=stitched.sigma,
                              coverage=map_diagnostics.coverage, normalization=map_diagnostics.normalization,
                              profile=(payload.unit, payload.radial, payload.intensity, payload.sigma,
                                       diagnostics.coverage, diagnostics.normalization))
            result_projection = project_analysis_artifact_result(
                **result,
                **_native_artifact_args(self.request, records),
                gi_cuts=_gi_cuts(plan, scientific.gi_cuts),
                gi_map=_gi_map(scientific.gi_map),
            )
        except AnalysisArtifactProjectionInvalid:
            return self._terminal(
                ModuleDisposition.FAILED,
                "STITCH_RESULT_STORAGE_PROJECTION_INVALID",
            )
        attestation = {
            "schema_version": "analysis-execution-attestation-v1",
            "module_request_fingerprint": self.request.module.fingerprint,
            "result_projection_policy": result_projection.policy,
            "result_fingerprint": result_projection.result_fingerprint,
            "selected_frame_count": scientific.selected_frame_count,
            "release_check_frame_count": scientific.release_check_frame_count,
            "release_check_passed": True,
            "q_root_policy": "shared_ultimate_ndarray_root_weakref_v1",
            "xu_runtime": scientific.runtime.to_attestation(),
        }
        attestation_digest = analysis_execution_attestation_digest(
            self.request.module.output.kind,
            attestation,
            request_fingerprint=self.request.module.fingerprint,
        )
        try:
            bound = module_artifact_request(
                self.request.module,
                provenance,
                execution_attestation=attestation,
                execution_attestation_digest=attestation_digest,
            )
            self._execution_attestation_json = bound.execution_attestation_json
            self._execution_attestation_digest = attestation_digest
            self._emit("projection", total - 2, total)
            self._output = admit_module_artifact(
                self.request.module,
                provenance,
                execution_attestation=attestation,
                execution_attestation_digest=attestation_digest,
                cancel_token=cancel_token,
                coordinator=self.coordinator,
                protected_inputs=_protected_stitch_inputs(self.request),
            )
        except ModuleArtifactRefused as error:
            disposition = (
                ModuleDisposition.CANCELLED
                if error.code == "CANCELLED"
                else ModuleDisposition.REFUSED
            )
            return self._terminal(disposition, error.code, refusal_diagnostic(error))
        except FileExistsError as error:
            return self._terminal(ModuleDisposition.REFUSED, "OUTPUT_EXISTS", str(error))
        except BaseException as error:
            return self._terminal(
                ModuleDisposition.FAILED,
                "OUTPUT_ADMISSION_FAILED",
                _failure_diagnostic(error),
            )

        def require_current_effective_geometry() -> None:
            try:
                self._current_live(cancel_token, readiness=False)
                revalidate_mask(plan._mask_receipt)
                revalidate_xu_stitch_calibration(plan.calibration)
                runtime_owner = xu_runtime_session()
                with runtime_owner as session:
                    current = resolve_xu_stitch_effective_geometry(
                        plan.calibration,
                        session,
                        metadata_energy_eV=plan.metadata_energy_eV,
                    ).projection
                if (
                    runtime_owner.execution_record is None
                    or current.fingerprint != plan.effective_geometry.fingerprint
                    or current.to_provenance()
                    != plan.effective_geometry.to_provenance()
                ):
                    raise ModuleArtifactRefused(
                        "XU_EFFECTIVE_GEOMETRY_MISMATCH"
                    )
            except ModuleArtifactRefused:
                raise
            except (
                XuRuntimeUnsupported,
                XuStitchCalibrationRefused,
                XuStitchScienceRefused,
                StitchOperationRefused,
            ) as error:
                raise ModuleArtifactRefused(error.code, refusal_diagnostic(error)) from error

        def writer(entry) -> None:
            revalidate_xu_stitch_calibration(plan.calibration)
            _write_record(entry, self.request.module.output.target, result_projection,
                          _native_artifact_args(self.request, records), self._angular_support)
            revalidate_xu_stitch_calibration(plan.calibration)

        try:
            terminal = self._output.publish(
                writer,
                cancel_token=cancel_token,
                prepublish_check=require_current_effective_geometry,
            )
        except AnalysisArtifactCleanupPending as error:
            self._state = "cleanup_pending"
            raise StitchOperationCleanupPending(self) from error
        self._emit("publish", total - 1, total)
        return self._strict_result(terminal, total=total)

    def run(self, *args, **kwargs):
        """The Run as one SPEC capture scope: each SPEC file is parsed once per Run, and every later check reads
        the live file for its scan occurrence (NEXT-1219-SPEC-OCCURRENCE)."""
        from xrd_tools.io.spec import spec_capture_scope
        with spec_capture_scope():
            return self._run(*args, **kwargs)

    def _run(
        self,
        *,
        cancel_token: threading.Event | None = None,
        progress_callback: Callable[[ModuleProgress], object] | None = None,
        workers: int = 1,
        angular_support=None,
        on_accepted=None,
    ) -> StitchOperationResult:
        """``angular_support``: the support capture policy (an ``AngularSupportPolicy``; None: the default).

        ``workers``: the frames integrated at once (Int's Cores, capped as Int caps them:
        ``reduction_worker_cap``); the result is the same for any count, so it is no part of the request.
        pyFAI MultiGeometry integrates them on the workers; xrayutilities keeps its own work on this
        thread (its runtime is one per process) and bins them on the workers."""
        if self._state != "new":
            raise RuntimeError("Stitch execution is one-shot")
        if cancel_token is not None and type(cancel_token) is not threading.Event:
            raise TypeError("Stitch cancellation token must be exact threading.Event")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("Stitch progress callback must be callable")
        if type(workers) is not int or workers < 1:
            raise ValueError("Stitch workers must be a positive int")
        self._state = "running"
        self._progress_callback = progress_callback
        self._live_accept_callback = on_accepted
        try:
            self._current_live(cancel_token)
        except StitchOperationRefused as error:
            if error.code == "CANCELLED":
                return self._terminal(ModuleDisposition.CANCELLED, error.code)
            return self._terminal(ModuleDisposition.REFUSED, error.code, refusal_diagnostic(error))
        from xrd_tools.analysis.angular_support import AngularSupportPolicy
        policy = AngularSupportPolicy() if angular_support is None else angular_support
        if type(policy) is not AngularSupportPolicy:
            raise TypeError("angular_support must be an AngularSupportPolicy or None")
        self._support_policy = policy
        if type(self.request.plan) is XuStitchOperationPlan:
            return self._run_xu(cancel_token=cancel_token, workers=reduction_worker_cap(workers))
        labels = self.request.module.source.selected_labels
        science_total = len(labels) + 1
        total = science_total + 3
        self._emit("geometry", 0, total)
        if cancel_token is not None and cancel_token.is_set():
            return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
        try:
            raw = _revalidate_geometry(self.request.plan.geometry)
            records, frame_callback = capture_callback(self.request)
            diffractometer, orientation = _runtime_geometry(
                self.request.plan.geometry, raw, metadata_energy_eV=self.request.plan.metadata_energy_eV
            )
            effective_calibration = None
            if (
                self.request.plan.geometry.request.kind
                is StitchGeometryKind.PONI
            ):
                from xrd_tools.integrate.calibration import (
                    detector_calibration_projection,
                )

                effective_calibration = detector_calibration_projection(
                    diffractometer.calibration
                )
            expected_calibration = self.request.provenance["geometry"].get(
                "effective_calibration"
            )
            if (
                effective_calibration is None
            ) != (
                expected_calibration is None
            ) or (
                effective_calibration is not None
                and _canonical_json(effective_calibration)
                != _canonical_json(expected_calibration)
            ):
                raise StitchOperationRefused(
                    "GEOMETRY_EFFECTIVE_CALIBRATION_MISMATCH",
                    "runtime calibration differs from the receipt-bound projection",
                )
            runtime_plan = _runtime_plan(self.request.plan, diffractometer, label_saturation(self.request))
            self._emit("geometry", 1, total)
            with _requalified_stitch_source_for(
                self.request,
                cancel_token=cancel_token,
            ) as source:
                oriented = _OrientedSource(
                    source,
                    orientation,
                    self.request.plan.max_frame_bytes,
                )

                def science_progress(done: int, _inner_total: int) -> None:
                    self._emit("science", 1 + done, total)

                def cancelled():
                    if cancel_token is not None and cancel_token.is_set():
                        raise StitchCancelled("CANCELLED")

                hot, shape = _scan_bad_pixels(
                    self.request, lambda label: stitch_frame_signal(oriented, label, runtime_plan),
                    cancelled, lambda done: self._emit("hot-pixels", 1 + done, total))
                runtime_plan = replace(runtime_plan, bad_pixels=hot)
                screen = FrameScreen(self.request.plan.frame_screen, labels,
                                     _frame_screen_rows(self.request))
                support = _support_accumulator(self._support_policy, self.request.plan)
                self._accept_live(cancel_token)
                scientific = run_stitch(
                    runtime_plan,
                    oriented,
                    frame_indices=labels,
                    progress_callback=science_progress,
                    cancel_token=cancel_token,
                    collect_frame_records=False,
                    frame_record_callback=frame_callback,
                    frame_screen=screen,
                    workers=reduction_worker_cap(workers),
                    angular_support=support,
                )
                self._frame_screen = screen.summary()
                _record_frame_screen(records, screen.verdicts, self._frame_screen, oriented)
                self._bad_pixels = _record_bad_pixels(records, labels, hot, shape)
            self._current_live(cancel_token, readiness=False)
            _revalidate_geometry(self.request.plan.geometry)
            revalidate_mask(self.request.plan._mask_receipt)
        except StitchCancelled:
            return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
        except AnalysisSourceLeaseRefused as error:
            if error.code == "CANCELLED":
                return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
            return self._terminal(ModuleDisposition.REFUSED, error.code, refusal_diagnostic(error))
        except StitchOperationRefused as error:
            return self._terminal(ModuleDisposition.REFUSED, error.code, refusal_diagnostic(error))
        except BaseException as error:
            return self._terminal(
                ModuleDisposition.FAILED,
                "SCIENCE_FAILED",
                _failure_diagnostic(error),
            )
        if cancel_token is not None and cancel_token.is_set():
            return self._terminal(ModuleDisposition.CANCELLED, "CANCELLED")
        payload = scientific.payload
        if self.request.plan.mode == "1d":
            if type(payload) is not IntegrationResult1D:
                return self._terminal(ModuleDisposition.FAILED, "INVALID_SCIENCE_RESULT")
        elif type(payload) is not IntegrationResult2D:
            return self._terminal(ModuleDisposition.FAILED, "INVALID_SCIENCE_RESULT")
        diagnostics = scientific.auxiliary
        if type(diagnostics) is not StitchDiagnostics:
            return self._terminal(
                ModuleDisposition.FAILED,
                "INVALID_STITCH_DIAGNOSTICS",
            )
        native_map = self.request.plan.native_records and self.request.plan.mode == "2d"
        profile = scientific.profile
        if native_map and (type(profile) is not tuple or len(profile) != 2
                           or type(profile[0]) is not IntegrationResult1D
                           or type(profile[1]) is not StitchDiagnostics):
            return self._terminal(ModuleDisposition.FAILED, "INVALID_SCIENCE_RESULT")
        self._angular_support = _stitch_support(
            support, payload if self.request.plan.mode == "1d" else profile[0] if native_map else None,
            self.request.plan.radial_range, cancel_token, policy=self._support_policy)
        try:
            if self.request.plan.mode == "1d":
                axes = (("q", payload.radial),)
                axis_units = (("q", payload.unit),)
                artifact_kind = AnalysisArtifactKind.STITCH_1D
            else:
                axes = (
                    ("q", payload.radial),
                    ("chi", payload.azimuthal),
                )
                axis_units = (
                    ("q", payload.unit),
                    ("chi", payload.azimuthal_unit),
                )
                artifact_kind = AnalysisArtifactKind.STITCH_2D
            result_projection = _project_analysis_artifact_result_v1_compat(
                kind=artifact_kind,
                axes=axes,
                axis_units=axis_units,
                intensity=payload.intensity,
                sigma=payload.sigma,
                coverage=diagnostics.coverage,
                normalization=diagnostics.normalization,
                **_native_artifact_args(self.request, records),
                gi_cuts=_gi_cuts(self.request.plan, scientific.gi_cuts),
                gi_map=_gi_map(scientific.gi_map),
                profile=None if not native_map else (
                    profile[0].unit, profile[0].radial, profile[0].intensity, profile[0].sigma,
                    profile[1].coverage, profile[1].normalization),
            )
        except AnalysisArtifactProjectionInvalid:
            return self._terminal(
                ModuleDisposition.FAILED,
                "STITCH_RESULT_STORAGE_PROJECTION_INVALID",
            )
        provenance = self.request.provenance
        try:
            self._output = admit_module_artifact(
                self.request.module,
                provenance,
                cancel_token=cancel_token,
                coordinator=self.coordinator,
                protected_inputs=_protected_stitch_inputs(self.request),
            )
        except ModuleArtifactRefused as error:
            disposition = (
                ModuleDisposition.CANCELLED
                if error.code == "CANCELLED"
                else ModuleDisposition.REFUSED
            )
            return self._terminal(disposition, error.code, refusal_diagnostic(error))
        except FileExistsError as error:
            return self._terminal(ModuleDisposition.REFUSED, "OUTPUT_EXISTS", str(error))
        except BaseException as error:
            return self._terminal(
                ModuleDisposition.FAILED,
                "OUTPUT_ADMISSION_FAILED",
                _failure_diagnostic(error),
            )

        def writer(entry) -> None:
            _revalidate_geometry(self.request.plan.geometry)
            _write_record(entry, self.request.module.output.target, result_projection,
                          _native_artifact_args(self.request, records), self._angular_support)
            _revalidate_geometry(self.request.plan.geometry)

        def prepublish_check() -> None:
            try:
                self._current_live(cancel_token, readiness=False)
                _revalidate_geometry(self.request.plan.geometry)
                revalidate_mask(self.request.plan._mask_receipt)
            except StitchOperationRefused as error:
                raise ModuleArtifactRefused(error.code, refusal_diagnostic(error)) from error

        try:
            terminal = self._output.publish(
                writer,
                cancel_token=cancel_token,
                prepublish_check=prepublish_check,
            )
        except AnalysisArtifactCleanupPending as error:
            self._state = "cleanup_pending"
            raise StitchOperationCleanupPending(self) from error
        self._emit("publish", total - 1, total)
        return self._strict_result(terminal, total=total)

    def retry_cleanup(self) -> StitchOperationResult:
        if self._result is not None:
            return self._result
        if self._state != "cleanup_pending" or self._output is None:
            raise RuntimeError("Stitch execution has no retryable cleanup")
        try:
            terminal = self._output.retry_cleanup()
        except AnalysisArtifactCleanupPending as error:
            raise StitchOperationCleanupPending(self) from error
        total = len(self.request.module.source.selected_labels) + 4
        self._emit("publish", total - 1, total)
        return self._strict_result(terminal, total=total)

    def retry_verification(self) -> StitchOperationResult:
        """Retry only strict detached reload; never replay science or writing."""

        if self._result is not None:
            return self._result
        if (
            self._state != "verification_failed"
            or self._verification_terminal is None
            or self._verification_terminal.disposition is not ModuleDisposition.COMMITTED
        ):
            raise RuntimeError("Stitch execution has no retryable verification")
        total = len(self.request.module.source.selected_labels) + 4
        return self._strict_result(self._verification_terminal, total=total)


#: What a source file's revision changes in a stored input manifest.
_REVISION_KEYS = frozenset({"fingerprint", "revision", "primary_revision",
                            "module_source_fingerprint", "source_fingerprint"})


def _without_revisions(value, keys=_REVISION_KEYS):
    if type(value) is dict:
        return {key: _without_revisions(item, keys) for key, item in value.items() if key not in keys}
    if type(value) is list:
        return [_without_revisions(item, keys) for item in value]
    return value


def _manifest_currency_projection(value, keys=_REVISION_KEYS):
    """Ignore source revisions except those for files that supply selected image frames."""
    if type(value) is list:
        return [_manifest_currency_projection(item, keys) for item in value]
    if type(value) is not dict:
        return value
    file_key = next((key for key in ("files", "dependency_files") if type(value.get(key)) is list), None)
    image_files = set()
    if file_key is not None:
        for contribution in value.get("contributions", ()):
            if type(contribution) is not dict:
                continue
            ordinal = contribution.get("file_ordinal")
            if type(ordinal) is int:
                image_files.add(ordinal)
            for field in ("constituents", "point_raw_locators"):
                locators = contribution.get(field, ())
                for locator in (locators if type(locators) is list else ()):
                    if type(locator) is dict and type(locator.get("file_ordinal")) is int:
                        image_files.add(locator["file_ordinal"])
    projected = {}
    for key, item in value.items():
        if key in keys:
            continue
        if key == file_key:
            files = []
            for index, file in enumerate(item):
                if index not in image_files:
                    files.append(_without_revisions(file, keys))
                    continue
                projected_file = _without_revisions(file, keys - {"revision"})
                revision = file.get("revision") if type(file) is dict else None
                if type(revision) in (list, tuple) and len(revision) >= 5:
                    projected_file["revision"] = list(revision[3:5])
                files.append(projected_file)
            projected[key] = files
        else:
            projected[key] = _manifest_currency_projection(item, keys)
    return projected


def stitch_output_current(request: StitchOperationRequest) -> bool:
    """Whether ``request``'s output already holds its stitch: the same settings (the plan) over the
    same frames (sources, scans, images and motor readings). A Run in Append mode skips such an output
    (maintainer, 2026-09-29: "skip if something has already been processed with the same settings as
    before, else overwrite").

    Selected image sizes and mtimes must match; other file revisions are left out, so later SPEC
    scans leave an earlier scan's stitch standing. Same-size, same-mtime image rewrites are not
    detected. It reads the output's envelope only (``stitch_record_identity``); a missing, unreadable
    or foreign file at the target is not current.

    The recorded threshold policy must also match: it holds each member's resolved automatic ceiling
    (decision 39), which the plan does not, so an output made under the data-type rule is redone."""
    from xrd_tools.analysis.live_scans import LiveHandoffChanged, require_current_handoff

    try:
        require_current_handoff(request.live_handoff)
    except LiveHandoffChanged:
        return False
    target = Path(request.module.output.target)
    identity = stitch_record_identity(target) if target.is_file() else None
    if identity is None:
        return False
    plan_fingerprint, provenance = identity
    try:
        stored_provenance = json.loads(provenance)
        stored = stored_provenance["source"]["input_manifest"]
        planned = json.loads(json.dumps(request.manifest.to_provenance()))
        conditioning = (stored_provenance["plan"].get("conditioning"),
                        request.provenance["plan"].get("conditioning"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return (plan_fingerprint == request.module.plan_fingerprint
            and _manifest_currency_projection(stored) == _manifest_currency_projection(planned)
            and conditioning[0] == conditioning[1])


def run_stitch_operation(
    request: StitchOperationRequest,
    *,
    cancel_token: threading.Event | None = None,
    progress_callback: Callable[[ModuleProgress], object] | None = None,
    coordinator=None,
    workers: int = 1,
    angular_support=None,
    on_accepted=None,
) -> StitchOperationResult:
    """Run one prepared Stitch operation, retaining cleanup in its exception.

    ``angular_support`` is the support capture policy (None: the default policy)."""

    execution = StitchOperationExecution(request, coordinator=coordinator)
    return execution.run(
        cancel_token=cancel_token,
        progress_callback=progress_callback,
        workers=workers,
        angular_support=angular_support,
        on_accepted=on_accepted,
    )


def _support_accumulator(policy, plan):
    """The union owner for a MultiGeometry Stitch with a native radial profile, or None."""
    if policy is None or not policy.enabled:
        return None
    if plan.mode == "2d" and not plan.native_records:
        return None  # a map without its I(q) profile has no native radial profile
    from xrd_tools.analysis.angular_support import StitchSupportAccumulator
    return StitchSupportAccumulator(policy, backend="multigeometry")


def _xu_support_accumulator(policy):
    """The union owner for an xrayutilities Stitch (its I(q) is always the native radial profile), or None."""
    if policy is None or not policy.enabled:
        return None
    from xrd_tools.analysis.angular_support import XuSupportAccumulator
    return XuSupportAccumulator(policy)


def _stitch_support(accumulator, profile, radial_range, cancel_token, *, policy=None):
    """The union's support over ``profile``'s own bins; a kernel failure never fails the Stitch.

    With “Record angular coverage” off (``policy.enabled`` False) nothing was accumulated and the native profile
    carries ``recording_disabled``; a result without a native radial profile carries none.
    """
    from xrd_tools.core.angular_support import AngularSupportProfile, SupportReason
    if profile is None:
        return None
    if policy is not None and not policy.enabled:
        return AngularSupportProfile.unavailable(SupportReason.RECORDING_DISABLED, radial_unit=str(profile.unit))
    if accumulator is None:
        return None
    try:
        return accumulator.profile(radial=profile.radial, unit=str(profile.unit), radial_range=radial_range,
                                   cancel=None if cancel_token is None else cancel_token.is_set)
    except Exception as error:  # noqa: BLE001 - support is derived, never a reason to lose a Stitch
        logger.exception("Stitch angular support failed")
        return AngularSupportProfile.unavailable(SupportReason.UNQUALIFIED_GEOMETRY, radial_unit=str(profile.unit),
                                                 detail=f"support capture failed: {type(error).__name__}")


__all__ = [
    "StitchContribution",
    "StitchFoilNormalization",
    "StitchGeometryInput",
    "StitchGeometryKind",
    "StitchGeometryReceipt",
    "StitchInputManifestReceipt",
    "StitchManifestFile",
    "StitchOperationCleanupPending",
    "StitchOperationExecution",
    "StitchOperationPlan",
    "StitchOperationRefused",
    "StitchOperationRequest",
    "StitchOperationResult",
    "StitchOperationVerificationError",
    "XuStitchOperationPlan",
    "capture_stitch_geometry",
    "prepare_stitch_operation",
    "read_stitch_contributor_view",
    "run_stitch_operation",
    "stitch_output_current",
    "stitch_transmission_members",
]
