"""Engine-light custody for the canonical RSM geometry authority."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
import hashlib
from importlib import resources
import json
import math
import os
from pathlib import Path
import posixpath
import stat
from types import MappingProxyType
from typing import TYPE_CHECKING

from xrd_tools.analysis.canonical_fingerprint import analysis_canonical_fingerprint
from xrd_tools.io import descriptor_path
from xrd_tools.io.descriptor_path import (
    chain_components,
    chain_drift,
    directory_identity,
)
from xrd_tools.io.stat_identity import identity_ctime_ns

if TYPE_CHECKING:
    from xrd_tools.integrate.calibration_setup import CalibrationSetup


_MAX_ASSET_BYTES = 65_536
_MAX_DEPTH = 6
_MAX_NODES = 256
_MAX_STRING_LENGTH = 256
_MAX_PATH_UTF8_BYTES = 4_096
_RESOURCE_PARTS = (
    "assets",
    "rsm",
    "ssrl17_2_psic_pilatus300k_sto_v1.json",
)
_RESOURCE_BYTE_COUNT = 745
_RESOURCE_SHA256 = (
    "0f22b00363ff93fec7b97c7b5c31f8b8e389aac3aae334cbadbc213b629d9f84"
)
_RESOURCE_SEMANTIC_FINGERPRINT = (
    "a5841542c58c5ff33899ef13a6f3883c6f6e356eefb11c41d1f24936eed9f0fa"
)
CANONICAL_RSM_GEOMETRY_LOCATOR = (
    "calibration/rsm/ssrl17_2_psic_pilatus300k_sto_v1.json"
)
_TOP_LEVEL_KEYS = {
    "schema",
    "version",
    "preset",
    "diffractometer",
    "detector",
    "validation",
}
_EXPECTED_VALUE = {
    "schema": "xdart.rsm_geometry",
    "version": 1,
    "preset": "ssrl17_2_psic_pilatus300k_sto",
    "diffractometer": {
        "preset": "psic",
        "sample_circles": ["x+", "z-", "y+", "z-"],
        "detector_circles": ["x+", "z-"],
        "r_i": [0.0, 1.0, 0.0],
        "camera": ["z-", "x-"],
        "hxrd_n": [0.0, 1.0, 0.0],
        "hxrd_q": [0.0, 0.0, 1.0],
        "hxrd_geometry": "real",
        "motor_roles": ["mu", "eta", "chi", "phi", "nu", "del"],
    },
    "detector": {
        "header": {
            "cch1": 97.0,
            "cch2": 243.0,
            "pwidth1": 0.172,
            "pwidth2": 0.172,
            "distance": 1014.7173,
            "Nch1": 195,
            "Nch2": 487,
        },
        "image_orientation": {
            "rotation": 0,
            "flip_vertical": False,
            "flip_horizontal": False,
            "transpose": False,
        },
        "roi": [0, -1, 0, -1],
    },
    "validation": {
        "notebook": "RSM_process.ipynb",
        "notebook_sha256": (
            "980d6caae252b86cfd68e7cc605621f16a539f341b8abdb2ab946d43d84808ac"
        ),
        "reference_scan": "43.1",
    },
}
_PROJECTION_FACTORY = object()
_INPUT_FACTORY = object()
_RECEIPT_FACTORY = object()
_EFFECTIVE_FACTORY = object()
_MEMBER_BINDING_FACTORY = object()
_CALIBRATION_FACTORY = object()
_PSIC_ROLES = ("mu", "eta", "chi", "phi", "nu", "del")
_FOURC_ROLES = ("th", "chi", "phi", "tth")
_HORIZONTAL_FOURC_TURN = {"x+": "z-", "z-": "x-", "x-": "z+", "z+": "x+"}
_DEFAULT_RSM_ROI = (0, -1, 0, -1)
_MAX_RSM_MEMBERS = 16


class RSMGeometryAssetRefused(ValueError):
    def __init__(self, code: str, message: str | None = None):
        if type(code) is not str or not code:
            raise TypeError("RSM geometry refusal code must be nonempty")
        self.code = code
        super().__init__(message or code)


def _refuse(code: str, message: str) -> None:
    raise RSMGeometryAssetRefused(code, message)


def _canonical_bytes(value: Mapping[str, object]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _bounded_projection(value: object, *, depth: int, budget: list[int]) -> None:
    if depth > _MAX_DEPTH:
        _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry exceeds depth 6")
    if type(value) is str:
        if len(value) > _MAX_STRING_LENGTH:
            _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry string is oversized")
        return
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry number is nonfinite")
        return
    if type(value) is dict:
        budget[0] += len(value)
        if budget[0] > _MAX_NODES:
            _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry is oversized")
        for key, item in value.items():
            if type(key) is not str or len(key) > _MAX_STRING_LENGTH:
                _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry key is invalid")
            _bounded_projection(item, depth=depth + 1, budget=budget)
        return
    if type(value) is list:
        budget[0] += len(value)
        if budget[0] > _MAX_NODES:
            _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry is oversized")
        for item in value:
            _bounded_projection(item, depth=depth + 1, budget=budget)
        return
    _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry value type is unsupported")


def _freeze(value: object) -> object:
    if type(value) is dict:
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(eq=False, frozen=True, slots=True)
class RSMGeometryAssetProjection:
    canonical_json: str
    byte_count: int
    raw_sha256: str
    semantic_fingerprint: str
    frozen_value: Mapping[str, object] = field(repr=False)
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        if (
            _claim is not _PROJECTION_FACTORY
            or type(self.canonical_json) is not str
            or self.byte_count != _RESOURCE_BYTE_COUNT
            or self.raw_sha256 != _RESOURCE_SHA256
            or self.semantic_fingerprint != _RESOURCE_SEMANTIC_FINGERPRINT
            or not isinstance(self.frozen_value, MappingProxyType)
        ):
            raise TypeError("RSM geometry projection is not factory-owned")

    @property
    def value(self) -> Mapping[str, object]:
        return self.frozen_value

    @property
    def content(self) -> bytes:
        return self.canonical_json.encode("utf-8")

    def __copy__(self):
        raise TypeError("RSM geometry projection is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("RSM geometry projection is not copyable")

    def __reduce__(self):
        raise TypeError("RSM geometry projection is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("RSM geometry projection is not serializable")


def parse_rsm_geometry_asset_bytes(raw: bytes) -> RSMGeometryAssetProjection:
    if type(raw) is not bytes or not 1 <= len(raw) <= _MAX_ASSET_BYTES:
        _refuse(
            "RSM_GEOMETRY_PARSE_FAILED",
            "geometry must be nonempty bounded exact bytes",
        )
    if raw.startswith(b"\xef\xbb\xbf") or b"\x00" in raw or raw.endswith(b"\n"):
        _refuse(
            "RSM_GEOMETRY_PARSE_FAILED",
            "geometry contains a BOM, NUL, or trailing newline",
        )
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_PARSE_FAILED", "geometry is not strict UTF-8"
        ) from error

    def object_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry has duplicate keys")
        return result

    def invalid_constant(_value):
        _refuse("RSM_GEOMETRY_PARSE_FAILED", "geometry has nonfinite JSON")

    try:
        value = json.loads(
            text,
            object_pairs_hook=object_pairs,
            parse_constant=invalid_constant,
        )
    except RSMGeometryAssetRefused:
        raise
    except (RecursionError, TypeError, ValueError) as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_PARSE_FAILED", "geometry is not one exact JSON object"
        ) from error
    if type(value) is not dict or set(value) != _TOP_LEVEL_KEYS:
        _refuse("RSM_GEOMETRY_SCHEMA_UNSUPPORTED", "geometry schema is unsupported")
    _bounded_projection(value, depth=1, budget=[0])
    try:
        canonical = _canonical_bytes(value)
    except (TypeError, ValueError, UnicodeError) as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_PARSE_FAILED", "geometry cannot be canonicalized"
        ) from error
    if canonical != raw:
        _refuse("RSM_GEOMETRY_NOT_CANONICAL", "geometry is not canonical JSON")
    if value != _EXPECTED_VALUE:
        _refuse(
            "RSM_GEOMETRY_SCHEMA_UNSUPPORTED",
            "geometry is not the authenticated SSRL 17-2 RSM v1 projection",
        )
    semantic = analysis_canonical_fingerprint("rsm-geometry-asset-v1", value)
    raw_sha256 = hashlib.sha256(raw).hexdigest()
    if (
        len(raw) != _RESOURCE_BYTE_COUNT
        or raw_sha256 != _RESOURCE_SHA256
        or semantic != _RESOURCE_SEMANTIC_FINGERPRINT
    ):
        _refuse(
            "RSM_GEOMETRY_SCHEMA_UNSUPPORTED",
            "geometry identity is not the authenticated RSM v1 projection",
        )
    return RSMGeometryAssetProjection(
        text,
        len(raw),
        raw_sha256,
        semantic,
        _freeze(value),
        _PROJECTION_FACTORY,
    )


def _state(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    # The ctime slot rides the tree-wide win32 seam: the descriptor and
    # pathname views of one file this module compares disagree on it there.
    return (
        int(value.st_mode),
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
        identity_ctime_ns(value.st_ctime_ns),
    )


# POSIX opens every component of the chain relative to the previous
# descriptor with O_NOFOLLOW|O_DIRECTORY, so nothing can be swapped for a
# link between two steps.  Windows can neither open a directory nor pass
# dir_fd (os.supports_dir_fd is empty there and the keyword raises
# NotImplementedError, which no OSError clause catches), so the chain is
# inspected component by component with lstat instead -- symbolic links
# and every other name-surrogate reparse point (junctions) refused -- the
# leaf is opened by name and must carry the inspected leaf's identity, and
# the same lexical chain is inspected again after the read.
_DESCRIPTOR_WALK = (
    os.open in getattr(os, "supports_dir_fd", frozenset())
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
)
# IsReparseTagNameSurrogate: the reparse point stands for another path.
_REPARSE_NAME_SURROGATE = 0x20000000
_NAMED_LEAF_FLAGS = (
    getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOINHERIT", 0)
)


def _is_link(value: os.stat_result) -> bool:
    """A symbolic link, or on Windows any junction-like reparse point."""
    return stat.S_ISLNK(value.st_mode) or bool(
        getattr(value, "st_reparse_tag", 0) & _REPARSE_NAME_SURROGATE
    )


def _exact_root(parts: tuple[str, ...]) -> bool:
    """*parts* starts at a filesystem root: ``/`` on POSIX; ``D:\\`` or
    ``\\\\server\\share\\`` on Windows, never a rootless drive or a
    drive-less root."""
    if not parts:
        return False
    if os.name == "nt":
        drive, root = os.path.splitdrive(parts[0])
        return bool(drive) and root == os.sep
    return parts[0] == os.sep


def _validate_exact_relative(locator: str) -> tuple[str, ...]:
    # A locator is spelled with ``/`` on every platform (the canonical one
    # is), so normalisation is judged on that spelling; where the host
    # separator differs, a host-spelled or drive-qualified locator is
    # refused rather than reinterpreted.
    if (
        type(locator) is not str
        or not locator
        or "\x00" in locator
        or posixpath.isabs(locator)
        or os.path.isabs(locator)
        or (os.sep != "/" and os.sep in locator)
        or os.path.splitdrive(locator)[0]
        or posixpath.normpath(locator) != locator
    ):
        raise TypeError("RSM geometry locator must be a normalized relative path")
    try:
        encoded = locator.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise TypeError("RSM geometry locator must be valid UTF-8 text") from error
    if len(encoded) > _MAX_PATH_UTF8_BYTES:
        raise TypeError("RSM geometry locator exceeds 4096 UTF-8 bytes")
    parts = Path(locator).parts
    if not parts or any(part in {"", os.curdir, os.pardir} for part in parts):
        raise TypeError("RSM geometry locator has an invalid component")
    return parts


@dataclass(eq=False, frozen=True, slots=True)
class RSMGeometryAssetInput:
    locator: str | Path
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        if _claim is not _INPUT_FACTORY:
            raise TypeError("RSM geometry input is not factory-owned")
        try:
            shown = os.fspath(self.locator)
        except TypeError as error:
            raise TypeError("RSM geometry locator must be path-like") from error
        _validate_exact_relative(shown)
        object.__setattr__(self, "locator", shown)

    def __copy__(self):
        raise TypeError("RSM geometry input is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("RSM geometry input is not copyable")

    def __reduce__(self):
        raise TypeError("RSM geometry input is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("RSM geometry input is not serializable")

    def __replace__(self, /, **_changes):
        raise TypeError("RSM geometry input is not replaceable")


def rsm_geometry_asset_input(locator: str | Path) -> RSMGeometryAssetInput:
    """Create one immutable, factory-owned RSM geometry locator request."""

    return RSMGeometryAssetInput(locator, _INPUT_FACTORY)


@dataclass(eq=False, frozen=True, slots=True)
class RSMCalibrationGeometryInput:
    """The Calibration row's file (a calibration window's pyFAI file, or its xrayutilities partner), Project
    relative: RSM's geometry from the reused calibration (AUD-9 stage 2b C7b)."""

    locator: str | Path
    #: Use the calibration's refinement (offsets, mount, energy offset): on by default, optional.
    refinement: bool = True
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        if _claim is not _INPUT_FACTORY or type(self.refinement) is not bool:
            raise TypeError("RSM calibration input is not factory-owned")
        try:
            shown = os.fspath(self.locator)
        except TypeError as error:
            raise TypeError("RSM calibration locator must be path-like") from error
        _validate_exact_relative(shown)
        object.__setattr__(self, "locator", shown)

    def __copy__(self):
        raise TypeError("RSM calibration input is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("RSM calibration input is not copyable")

    def __reduce__(self):
        raise TypeError("RSM calibration input is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("RSM calibration input is not serializable")

    def __replace__(self, /, **_changes):
        raise TypeError("RSM calibration input is not replaceable")


def rsm_calibration_geometry_input(locator: str | Path, *, refinement: bool = True) -> RSMCalibrationGeometryInput:
    """Create one immutable, factory-owned Calibration-row locator request."""

    return RSMCalibrationGeometryInput(locator, refinement, _INPUT_FACTORY)


def _project_path(project_root: str | Path) -> str:
    try:
        shown = os.fspath(project_root)
    except TypeError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_PROJECT_INVALID", "Project must be path-like"
        ) from error
    if type(shown) is not str or not shown or "\x00" in shown:
        _refuse("RSM_GEOMETRY_PROJECT_INVALID", "Project path is invalid")
    try:
        encoded = shown.encode("utf-8", errors="strict")
        if len(encoded) > _MAX_PATH_UTF8_BYTES:
            raise ValueError("Project path exceeds 4096 UTF-8 bytes")
        project = os.path.normpath(os.path.abspath(shown))
        if len(project.encode("utf-8", errors="strict")) > _MAX_PATH_UTF8_BYTES:
            raise ValueError("normalized Project path exceeds 4096 UTF-8 bytes")
    except (OSError, ValueError, UnicodeEncodeError) as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_PROJECT_INVALID", "Project path cannot be normalized"
        ) from error
    project_parts = Path(project).parts
    current = project_parts[0] if project_parts else os.sep
    try:
        for part in project_parts[1:]:
            current = os.path.join(current, part)
            state = os.lstat(current)
            if _is_link(state):
                _refuse(
                    "RSM_GEOMETRY_SYMLINK_REFUSED",
                    "Project ancestry traverses a symbolic link",
                )
            if not stat.S_ISDIR(state.st_mode):
                _refuse("RSM_GEOMETRY_PROJECT_INVALID", "Project is not a directory")
    except FileNotFoundError:
        _refuse("RSM_GEOMETRY_PROJECT_INVALID", "Project does not exist")
    except OSError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_PROJECT_INVALID", "Project ancestry is unavailable"
        ) from error
    return project


def _open_no_follow_chain(
    project: str,
    relative: str,
    *,
    final_flags: int | None = None,
    final_mode: int = 0o644,
) -> tuple[int, tuple[tuple[int, int, int, int, int, int], ...]]:
    relative_parts = _validate_exact_relative(relative)
    project_parts = Path(project).parts
    if not _DESCRIPTOR_WALK:
        return _open_inspected_chain(
            project_parts, relative_parts, final_flags, final_mode
        )
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if final_flags is None:
        final_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptors: list[int] = []
    states: list[tuple[int, int, int, int, int, int]] = []
    try:
        current = os.open(project_parts[0], directory_flags)
        descriptors.append(current)
        states.append(_state(os.fstat(current)))
        for part in project_parts[1:] + relative_parts[:-1]:
            current = os.open(part, directory_flags, dir_fd=current)
            descriptors.append(current)
            state = os.fstat(current)
            if not stat.S_ISDIR(state.st_mode):
                raise OSError("ancestry component is not a directory")
            states.append(_state(state))
        descriptor = os.open(relative_parts[-1], final_flags, final_mode, dir_fd=current)
        states.append(_state(os.fstat(descriptor)))
    except FileNotFoundError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_UNAVAILABLE", "geometry path is unavailable"
        ) from error
    except OSError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_SYMLINK_REFUSED",
            "geometry path cannot be opened without link traversal",
        ) from error
    finally:
        for opened in reversed(descriptors):
            try:
                os.close(opened)
            except OSError:
                pass
    return descriptor, tuple(states)


def _open_inspected_chain(
    project_parts: tuple[str, ...],
    relative_parts: tuple[str, ...],
    final_flags: int | None,
    final_mode: int,
) -> tuple[int, tuple[tuple[int, int, int, int, int, int], ...]]:
    """The no-dir_fd walk: lstat every component, open the leaf by name."""
    flags = (os.O_RDONLY if final_flags is None else final_flags) | _NAMED_LEAF_FLAGS
    states: list[tuple[int, int, int, int, int, int]] = []
    current = project_parts[0]
    inspected: os.stat_result | None = None
    try:
        states.append(_state(os.lstat(current)))
        for part in project_parts[1:] + relative_parts[:-1]:
            current = os.path.join(current, part)
            value = os.lstat(current)
            if _is_link(value):
                raise OSError("ancestry component is a link")
            if not stat.S_ISDIR(value.st_mode):
                raise OSError("ancestry component is not a directory")
            states.append(_state(value))
        leaf = os.path.join(current, relative_parts[-1])
        try:
            inspected = os.lstat(leaf)
        except FileNotFoundError:
            if not flags & os.O_CREAT:
                raise
        if inspected is not None:
            if _is_link(inspected):
                raise OSError("geometry path is a link")
            if not stat.S_ISREG(inspected.st_mode):
                # Settled before the open: a directory cannot be opened
                # here and a pipe would block it.  POSIX reports the same
                # refusal from the caller's fstat.
                _refuse("RSM_GEOMETRY_NOT_REGULAR", "geometry is not regular")
        descriptor = os.open(leaf, flags, final_mode)
    except FileNotFoundError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_UNAVAILABLE", "geometry path is unavailable"
        ) from error
    except OSError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_SYMLINK_REFUSED",
            "geometry path cannot be opened without link traversal",
        ) from error
    try:
        if inspected is None:
            inspected = os.lstat(leaf)
        if _state(os.fstat(descriptor)) != _state(inspected):
            raise OSError("geometry leaf changed between inspection and open")
    except OSError as error:
        os.close(descriptor)
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_SYMLINK_REFUSED",
            "geometry path cannot be opened without link traversal",
        ) from error
    states.append(_state(inspected))
    return descriptor, tuple(states)


def _lexical_chain_states(
    project: str, relative: str
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    project_parts = Path(project).parts
    states = [_state(os.lstat(project_parts[0]))]
    current = project_parts[0]
    for part in project_parts[1:] + _validate_exact_relative(relative):
        current = os.path.join(current, part)
        value = os.lstat(current)
        if _is_link(value):
            _refuse("RSM_GEOMETRY_SYMLINK_REFUSED", "geometry ancestry changed")
        states.append(_state(value))
    return tuple(states)


def _capture_exact(
    project: str, relative: str
) -> tuple[bytes, tuple[int, int, int, int, int, int]]:
    try:
        before_chain = _lexical_chain_states(project, relative)
        descriptor, opened_chain = _open_no_follow_chain(project, relative)
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                _refuse("RSM_GEOMETRY_NOT_REGULAR", "geometry is not regular")
            raw = os.read(descriptor, _MAX_ASSET_BYTES + 1)
            trailing = os.read(descriptor, 1)
            closed = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        current_chain = _lexical_chain_states(project, relative)
    except RSMGeometryAssetRefused:
        raise
    except OSError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_UNAVAILABLE", "geometry cannot be captured"
        ) from error
    components = chain_components(project, relative)
    drift = (
        chain_drift(before_chain, opened_chain, components)
        or chain_drift(opened_chain, current_chain, components)
    )
    if (
        trailing
        or len(raw) != int(opened.st_size)
        or drift is not None
        or opened_chain[-1] != _state(opened)
        or _state(opened) != _state(closed)
    ):
        _refuse(
            "RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH",
            "geometry changed during capture"
            + ("" if drift is None else f": {drift}"),
        )
    return raw, _state(closed)


def canonical_rsm_geometry_resource_bytes() -> bytes:
    try:
        package_node = resources.files("xrd_tools")
        package = os.fspath(package_node)
        if (
            type(package) is not str
            or not package
            or "\x00" in package
            or not os.path.isabs(package)
            or os.path.normpath(package) != package
        ):
            raise OSError("package root is not an exact absolute path")
        package.encode("utf-8", errors="strict")
        package_parts = Path(package).parts
        if not _exact_root(package_parts) or any(
            part in {"", os.curdir, os.pardir} for part in package_parts[1:]
        ):
            raise OSError("package root is not canonical")
        # Locators are ``/``-spelled on every platform.
        relative = "/".join(_RESOURCE_PARTS)
        raw, _revision = _capture_exact(package, relative)
        parse_rsm_geometry_asset_bytes(raw)
        return raw
    except (
        FileNotFoundError,
        OSError,
        TypeError,
        UnicodeEncodeError,
        ValueError,
        RSMGeometryAssetRefused,
    ) as error:
        raise RSMGeometryAssetRefused(
            "RSM_CANONICAL_ASSET_UNAVAILABLE",
            "canonical RSM geometry resource is unavailable",
        ) from error


@dataclass(eq=False, frozen=True, slots=True)
class RSMGeometryAssetReceipt:
    request: RSMGeometryAssetInput = field(repr=False)
    project_root: str = field(repr=False)
    lexical_relative_path: str
    resolved_relative_path: str
    byte_count: int
    raw_sha256: str
    semantic_fingerprint: str
    file_revision: tuple[int, int, int, int, int, int]
    receipt_fingerprint: str
    projection: RSMGeometryAssetProjection
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        if (
            _claim is not _RECEIPT_FACTORY
            or type(self.request) is not RSMGeometryAssetInput
            or type(self.projection) is not RSMGeometryAssetProjection
            or type(self.file_revision) is not tuple
            or len(self.file_revision) != 6
            or self.byte_count != self.projection.byte_count
            or self.raw_sha256 != self.projection.raw_sha256
            or self.semantic_fingerprint != self.projection.semantic_fingerprint
            or type(self.receipt_fingerprint) is not str
            or len(self.receipt_fingerprint) != 64
        ):
            raise TypeError("RSM geometry receipt is not factory-owned")

    @property
    def content(self) -> bytes:
        return self.projection.content

    @property
    def fingerprint(self) -> str:
        return self.receipt_fingerprint

    @property
    def file_state(self) -> tuple[int, int, int, int, int, int]:
        return self.file_revision

    def __copy__(self):
        raise TypeError("RSM geometry receipt is not copyable")

    def __deepcopy__(self, _memo):
        raise TypeError("RSM geometry receipt is not copyable")

    def __reduce__(self):
        raise TypeError("RSM geometry receipt is not serializable")

    def __reduce_ex__(self, _protocol):
        raise TypeError("RSM geometry receipt is not serializable")


def capture_rsm_geometry_asset(
    request: RSMGeometryAssetInput, *, project_root: str | Path
) -> RSMGeometryAssetReceipt:
    if type(request) is not RSMGeometryAssetInput:
        raise TypeError("RSM geometry capture requires exact input")
    project = _project_path(project_root)
    relative = request.locator
    raw, revision = _capture_exact(project, relative)
    projection = parse_rsm_geometry_asset_bytes(raw)
    target = os.path.join(project, relative)
    resolved_project = os.path.realpath(project)
    resolved_target = os.path.realpath(target)
    try:
        if os.path.commonpath((resolved_project, resolved_target)) != resolved_project:
            raise ValueError
    except ValueError:
        _refuse("RSM_GEOMETRY_OUTSIDE_PROJECT", "geometry resolves outside Project")
    resolved_relative = Path(
        os.path.relpath(resolved_target, resolved_project)
    ).as_posix()
    if resolved_relative != relative:
        _refuse("RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH", "geometry spelling changed")
    identity = (
        relative,
        resolved_relative,
        revision,
        projection.byte_count,
        projection.raw_sha256,
        projection.semantic_fingerprint,
    )
    fingerprint = analysis_canonical_fingerprint(
        "rsm-geometry-receipt-v1", identity
    )
    return RSMGeometryAssetReceipt(
        request,
        project,
        relative,
        resolved_relative,
        projection.byte_count,
        projection.raw_sha256,
        projection.semantic_fingerprint,
        revision,
        fingerprint,
        projection,
        _RECEIPT_FACTORY,
    )


def revalidate_rsm_geometry_asset(receipt: RSMGeometryAssetReceipt) -> bytes:
    if type(receipt) is not RSMGeometryAssetReceipt:
        raise TypeError("RSM geometry revalidation requires exact receipt")
    current = capture_rsm_geometry_asset(
        receipt.request, project_root=receipt.project_root
    )
    if (
        current.lexical_relative_path != receipt.lexical_relative_path
        or current.resolved_relative_path != receipt.resolved_relative_path
        or current.file_revision != receipt.file_revision
        or current.receipt_fingerprint != receipt.receipt_fingerprint
        or current.content != receipt.content
    ):
        _refuse(
            "RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH",
            "geometry no longer matches its receipt",
        )
    return current.content


def _uncopyable_geometry_value(kind: str):
    def copy_value(self):
        raise TypeError(f"{kind} is not copyable")

    def deepcopy_value(self, _memo):
        raise TypeError(f"{kind} is not copyable")

    def reduce_value(self):
        raise TypeError(f"{kind} is not serializable")

    def reduce_ex_value(self, _protocol):
        raise TypeError(f"{kind} is not serializable")

    def replace_value(self, /, **_changes):
        raise TypeError(f"{kind} is not replaceable")

    return (
        copy_value,
        deepcopy_value,
        reduce_value,
        reduce_ex_value,
        replace_value,
    )


def _valid_effective_roi(roi, header) -> bool:
    if type(roi) is not tuple or len(roi) != 4 or any(type(bound) is not int for bound in roi):
        return False
    if roi == _DEFAULT_RSM_ROI:
        return True
    row0, row1, column0, column1 = roi
    return (0 <= row0 and row0 + 2 <= row1 < header.Nch1
            and 0 <= column0 and column0 + 2 <= column1 < header.Nch2)


@dataclass(eq=False, frozen=True, slots=True)
class RSMEffectiveGeometry:
    """One immutable lowering of the authenticated RSM geometry asset."""

    asset_receipt_fingerprint: str
    asset_semantic_fingerprint: str
    diffractometer_projection: object = field(repr=False)
    detector_header: object
    image_orientation: object
    roi: tuple[int, int, int, int]
    runtime_requirements: object
    fingerprint: str
    #: "asset": the canonical geometry asset; "calibration": a calibration window's xrayutilities partner
    #: (``RSMCalibrationGeometryReceipt``, AUD-9 stage 2b C7b), whose semantic fingerprint is its own.
    source: str = "asset"
    #: A calibration's refinement, applied (AUD-9 stage 2b C7b; the maintainer: "when the refinement is done it
    #: should be used, but it should remain optional"): xrayutilities' mount (detrot, tilt, tiltazimuth in the
    #: raw frame), each circle's zero offset (mu, eta, chi, phi, nu, del) and the energy offset; zeros otherwise.
    area_mount: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angle_offsets: tuple[float, ...] = ()
    energy_offset_eV: float = 0.0
    refinement: bool = False
    #: The calibration's recorded energy (its source energy where it refined one), for the Preview's 2 % warning.
    calibration_energy_eV: float | None = None
    #: Where the circle directions came from, for Preview (decision 2); the directions themselves are in the
    #: diffractometer and the fingerprint.
    circle_directions: str | None = None
    #: The instrument record is psic's mirror image (``InstrumentGeometry.is_mirror``): RSM maps through the mirror
    #: into SPEC's handedness (``PixelQMap.mirror``). In the fingerprint only when set.
    mirror: bool = False
    #: Fourc maps in SPEC's Eulerian frame, with the laboratory plane carried separately.
    scattering_plane: str | None = None
    motor_roles: tuple[str, ...] = _PSIC_ROLES
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        if (
            _claim is not _EFFECTIVE_FACTORY
            or type(self.asset_receipt_fingerprint) is not str
            or len(self.asset_receipt_fingerprint) != 64
            or self.source not in {"asset", "calibration"}
            or type(self.mirror) is not bool
            or (self.mirror and self.source != "calibration")
            or self.scattering_plane not in (None, "vertical", "horizontal")
            or (self.scattering_plane is not None and (self.source != "calibration" or self.mirror))
            or self.motor_roles != (_PSIC_ROLES if self.scattering_plane is None else _FOURC_ROLES)
            or (self.source == "asset"
                and self.asset_semantic_fingerprint != _RESOURCE_SEMANTIC_FINGERPRINT)
            or type(self.asset_semantic_fingerprint) is not str
            or len(self.asset_semantic_fingerprint) != 64
            or not _valid_effective_roi(self.roi, self.detector_header)
            or type(self.fingerprint) is not str
            or len(self.fingerprint) != 64
        ):
            raise TypeError("RSM effective geometry is not factory-owned")

    (
        __copy__,
        __deepcopy__,
        __reduce__,
        __reduce_ex__,
        __replace__,
    ) = _uncopyable_geometry_value("RSM effective geometry")


def crop_rsm_effective_geometry(
    geometry: RSMEffectiveGeometry, roi: tuple[int, int, int, int],
) -> RSMEffectiveGeometry:
    """Bind a smaller read box while keeping the original raw detector header."""
    from dataclasses import replace

    if type(geometry) is not RSMEffectiveGeometry:
        raise TypeError("RSM crop requires exact effective geometry")
    header = geometry.detector_header
    if not _valid_effective_roi(roi, header):
        raise ValueError("RSM crop needs at least 2 rows and 2 columns inside the detector")
    if roi == geometry.roi:
        return geometry
    region = ((0, header.Nch1 - 1, 0, header.Nch2 - 1)
              if geometry.roi == _DEFAULT_RSM_ROI else geometry.roi)
    if roi == region:
        return geometry
    row0, row1, column0, column1 = roi
    if not (region[0] <= row0 < row1 <= region[1] and region[2] <= column0 < column1 <= region[3]):
        raise ValueError("RSM crop must be inside the original read region")
    fingerprint = analysis_canonical_fingerprint("rsm-effective-geometry-crop-v1", (geometry.fingerprint, roi))
    return replace(geometry, roi=roi, fingerprint=fingerprint, _claim=_EFFECTIVE_FACTORY)


@dataclass(eq=False, frozen=True, slots=True)
class RSMMemberGeometryBinding:
    """One member ordinal's exact ordered motor-selector binding."""

    member_ordinal: int
    effective_geometry_fingerprint: str
    motor_selectors: tuple[tuple[str, object], ...]
    fingerprint: str
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        if (
            _claim is not _MEMBER_BINDING_FACTORY
            or type(self.member_ordinal) is not int
            or not 0 <= self.member_ordinal < _MAX_RSM_MEMBERS
            or type(self.effective_geometry_fingerprint) is not str
            or len(self.effective_geometry_fingerprint) != 64
            or type(self.motor_selectors) is not tuple
            or tuple(item[0] for item in self.motor_selectors) not in (_PSIC_ROLES, _FOURC_ROLES)
            or type(self.fingerprint) is not str
            or len(self.fingerprint) != 64
        ):
            raise TypeError("RSM member geometry binding is not factory-owned")

    (
        __copy__,
        __deepcopy__,
        __reduce__,
        __reduce_ex__,
        __replace__,
    ) = _uncopyable_geometry_value("RSM member geometry binding")


def _effective_diffractometer_value(diffractometer: object) -> tuple[object, ...]:
    def mapping(value: object) -> tuple[object, ...]:
        return (value.source_motor, value.sign, value.offset)

    return (
        diffractometer.preset,
        tuple(
            mapping(getattr(diffractometer, name))
            for name in ("rot1", "rot2", "rot3", "incident_angle")
        ),
        tuple(diffractometer.sample_circles),
        tuple(diffractometer.detector_circles),
        tuple(diffractometer.r_i),
        tuple(diffractometer.camera),
        tuple(diffractometer.hxrd_n),
        tuple(diffractometer.hxrd_q),
        diffractometer.hxrd_geometry,
        tuple(mapping(item) for item in diffractometer.circle_motors),
        tuple(diffractometer.sample_motors),
        tuple(diffractometer.detector_motors),
        tuple(sorted(dict(diffractometer.qconv_kwargs).items())),
        tuple(sorted(dict(diffractometer.hxrd_kwargs).items())),
        tuple(sorted(dict(diffractometer.ang2q_kwargs).items())),
        diffractometer.calibration,
    )


def lower_rsm_effective_geometry(
    receipt: RSMGeometryAssetReceipt,
) -> RSMEffectiveGeometry:
    """Revalidate and lower the pinned psic asset or a calibration window's xrayutilities partner."""

    if type(receipt) is RSMCalibrationGeometryReceipt:
        return _lower_calibration_geometry(receipt)
    if type(receipt) is not RSMGeometryAssetReceipt:
        raise TypeError("RSM effective geometry requires an exact asset receipt")
    revalidate_rsm_geometry_asset(receipt)

    # These imports are intentionally delayed: importing the custody/parser
    # module itself remains stdlib-only and does not load NumPy or an engine.
    from xrd_tools.core.geometry.diffractometer import (
        Diffractometer,
        ImageOrientation,
    )
    from xrd_tools.core.geometry.pixel_q import DetectorHeader
    from xrd_tools.core.geometry.xu_runtime import (
        XuRuntimeRequirements,
        xu_runtime_requirements_projection,
    )

    value = receipt.projection.value
    diffractometer_value = value["diffractometer"]
    detector_value = value["detector"]
    roles = tuple(diffractometer_value["motor_roles"])
    if roles != _PSIC_ROLES:
        _refuse(
            "RSM_GEOMETRY_SCHEMA_UNSUPPORTED",
            "RSM motor role order is not the authenticated psic order",
        )
    diffractometer = Diffractometer.psic(
        mu=roles[0],
        eta=roles[1],
        chi=roles[2],
        phi=roles[3],
        nu=roles[4],
        del_=roles[5],
    )
    expected_diffractometer = (
        diffractometer_value["preset"],
        (
            (roles[4], 1.0, 0.0),
            (roles[5], 1.0, 0.0),
            ("", 1.0, 0.0),
            (roles[1], 1.0, 0.0),
        ),
        tuple(diffractometer_value["sample_circles"]),
        tuple(diffractometer_value["detector_circles"]),
        tuple(diffractometer_value["r_i"]),
        tuple(diffractometer_value["camera"]),
        tuple(diffractometer_value["hxrd_n"]),
        tuple(diffractometer_value["hxrd_q"]),
        diffractometer_value["hxrd_geometry"],
        tuple((role, 1.0, 0.0) for role in roles),
        (roles[1], roles[2], roles[3], roles[0]),
        (roles[5], roles[4]),
        (),
        (),
        (),
        None,
    )
    if _effective_diffractometer_value(diffractometer) != expected_diffractometer:
        _refuse(
            "RSM_GEOMETRY_LOWERING_MISMATCH",
            "Diffractometer.psic() differs from the authenticated asset",
        )
    if (
        diffractometer.calibration is not None
        or any(
            dict(getattr(diffractometer, name))
            for name in ("qconv_kwargs", "hxrd_kwargs", "ang2q_kwargs")
        )
    ):
        _refuse(
            "RSM_GEOMETRY_LOWERING_MISMATCH",
            "psic lowering contains undocumented calibration or kwargs",
        )
    # Diffractometer is frozen, but its three mapping fields are ordinary
    # dictionaries. Freeze those nested leaves before exposing the projection.
    for name in ("qconv_kwargs", "hxrd_kwargs", "ang2q_kwargs"):
        object.__setattr__(
            diffractometer,
            name,
            MappingProxyType(dict(getattr(diffractometer, name))),
        )

    header_value = detector_value["header"]
    detector_header = DetectorHeader(
        cch1=header_value["cch1"],
        cch2=header_value["cch2"],
        pwidth1=header_value["pwidth1"],
        pwidth2=header_value["pwidth2"],
        distance=header_value["distance"],
        Nch1=header_value["Nch1"],
        Nch2=header_value["Nch2"],
    )
    orientation_value = detector_value["image_orientation"]
    image_orientation = ImageOrientation(
        rotation=orientation_value["rotation"],
        flip_vertical=orientation_value["flip_vertical"],
        flip_horizontal=orientation_value["flip_horizontal"],
        transpose=orientation_value["transpose"],
    )
    roi = tuple(detector_value["roi"])
    requirements = XuRuntimeRequirements()
    identity = (
        receipt.receipt_fingerprint,
        receipt.semantic_fingerprint,
        expected_diffractometer,
        (
            detector_header.cch1,
            detector_header.cch2,
            detector_header.pwidth1,
            detector_header.pwidth2,
            detector_header.distance,
            detector_header.Nch1,
            detector_header.Nch2,
        ),
        (
            image_orientation.rotation,
            image_orientation.flip_vertical,
            image_orientation.flip_horizontal,
            image_orientation.transpose,
        ),
        roi,
        xu_runtime_requirements_projection(requirements),
    )
    fingerprint = analysis_canonical_fingerprint(
        "rsm-effective-geometry-v1", identity
    )
    return RSMEffectiveGeometry(
        receipt.receipt_fingerprint,
        receipt.semantic_fingerprint,
        diffractometer,
        detector_header,
        image_orientation,
        roi,
        requirements,
        fingerprint,
        _claim=_EFFECTIVE_FACTORY,
    )


def bind_rsm_member_geometry(
    effective_geometry: RSMEffectiveGeometry,
    *,
    member_ordinal: int,
    motor_selectors: tuple[tuple[str, object], ...],
) -> RSMMemberGeometryBinding:
    """Bind one member's exact motor occurrences to effective geometry."""

    if type(effective_geometry) is not RSMEffectiveGeometry:
        raise TypeError("RSM member binding requires exact effective geometry")
    if type(member_ordinal) is not int or not 0 <= member_ordinal < _MAX_RSM_MEMBERS:
        raise TypeError("RSM member ordinal must be an exact integer from 0 to 15")
    roles = effective_geometry.motor_roles
    if roles == _FOURC_ROLES and type(motor_selectors) is tuple and len(motor_selectors) != len(roles):
        raise ValueError("RSM fourc needs four motor selectors")
    if type(motor_selectors) is not tuple or len(motor_selectors) != len(roles):
        count = "six" if roles == _PSIC_ROLES else "four"
        raise TypeError(f"RSM motor selectors must be one exact {count}-tuple")
    from xrd_tools.analysis.module_transaction import MetadataColumnSelector

    admitted: list[tuple[str, MetadataColumnSelector]] = []
    for expected_role, item in zip(roles, motor_selectors, strict=True):
        if (
            type(item) is not tuple
            or len(item) != 2
            or item[0] != expected_role
            or type(item[1]) is not MetadataColumnSelector
        ):
            raise TypeError("RSM motor selector binding is invalid")
        admitted.append((expected_role, item[1]))
    keys = tuple((selector.name, selector.occurrence) for _role, selector in admitted)
    if len(set(keys)) != len(keys):
        raise ValueError("RSM motor selector occurrences must be unique")
    frozen = tuple(admitted)
    fingerprint = analysis_canonical_fingerprint(
        "rsm-member-geometry-binding-v1",
        (
            member_ordinal,
            effective_geometry.fingerprint,
            tuple(
                (role, selector.name, selector.occurrence)
                for role, selector in frozen
            ),
        ),
    )
    return RSMMemberGeometryBinding(
        member_ordinal,
        effective_geometry.fingerprint,
        frozen,
        fingerprint,
        _MEMBER_BINDING_FACTORY,
    )


def rsm_effective_pixel_q_map(effective_geometry: RSMEffectiveGeometry):
    """Build the exact PixelQMap projection for one effective geometry."""

    if type(effective_geometry) is not RSMEffectiveGeometry:
        raise TypeError("RSM PixelQMap requires exact effective geometry")
    from xrd_tools.core.geometry.pixel_q import PixelQMap

    return PixelQMap(
        effective_geometry.diffractometer_projection,
        effective_geometry.detector_header,
        area_mount=effective_geometry.area_mount,
        angle_offsets=effective_geometry.angle_offsets,
        energy_offset_eV=effective_geometry.energy_offset_eV,
        mirror=effective_geometry.mirror,
    )


@dataclass(eq=False, frozen=True, slots=True)
class RSMCalibrationGeometryReceipt:
    """RSM's instrument geometry from a calibration made in the calibration window (AUD-9 stage 2b C7b; the
    maintainer: "the idea is to reuse what was developed for stitch, not use the calibration that was done in
    stitch"). It is the window's xrayutilities partner (``<name>.xu.json``, beside the pyFAI file on the
    Calibration row), captured by the same authenticated reader Stitch's xrayutilities backend uses. It names the
    same custody facts as an asset receipt, so the operation's provenance keeps its form."""

    calibration: object = field(repr=False)
    project_root: str = field(repr=False)
    lexical_relative_path: str
    resolved_relative_path: str
    byte_count: int
    raw_sha256: str
    semantic_fingerprint: str
    receipt_fingerprint: str
    setup: CalibrationSetup = field(repr=False)
    motor_aliases: tuple[tuple[str, str], ...]
    refinement: bool = True
    #: Canonical JSON for the instrument record that supplies circle directions. Psic uses the partner's
    #: provenance. Fourc uses the setup's instrument, which also supplies the scattering plane.
    instrument_record: str | None = None
    _claim: InitVar[object] = None

    def __post_init__(self, _claim: object) -> None:
        from xrd_tools.analysis.xu_stitch_calibration import XuStitchCalibrationReceipt
        if (
            _claim is not _CALIBRATION_FACTORY
            or type(self.refinement) is not bool
            or not (self.instrument_record is None or type(self.instrument_record) is str)
            or type(self.calibration) is not XuStitchCalibrationReceipt
            or self.setup.xu_receipt is not self.calibration
            or self.project_root != self.calibration.project_root
            or self.byte_count != self.calibration.byte_count
            or self.raw_sha256 != self.calibration.raw_sha256
            or self.semantic_fingerprint != self.calibration.semantic_fingerprint
            or type(self.receipt_fingerprint) is not str
            or len(self.receipt_fingerprint) != 64
        ):
            raise TypeError("RSM calibration geometry receipt is not factory-owned")

    @property
    def fingerprint(self) -> str:
        return self.receipt_fingerprint

    @property
    def content_identity(self) -> tuple[tuple[str, str | None], ...]:
        return self.setup.content_identity

    (
        __copy__,
        __deepcopy__,
        __reduce__,
        __reduce_ex__,
        __replace__,
    ) = _uncopyable_geometry_value("RSM calibration geometry receipt")


def rsm_calibration_project_file(locator: str | Path, *, project_root: str | Path) -> tuple[Path, Path]:
    """Return the resolved Project and exact contained calibration path before a read."""
    root = Path(project_root).expanduser().resolve()
    named = root / Path(locator).expanduser()
    if not named.is_relative_to(root) or named.resolve() != named:
        _refuse("RSM_CALIBRATION_UNSUPPORTED", "Calibration must be an exact file inside the Project")
    return root, named


def capture_rsm_calibration_geometry(
    locator: str | Path,
    *,
    project_root: str | Path,
    refinement: bool = True,
    expected_content_identity: tuple[tuple[str, str | None], ...] = (),
) -> RSMCalibrationGeometryReceipt:
    """Capture the verified pair or explicitly selected XU asset and its recorded defaults."""
    from xrd_tools.integrate.calibration_setup import read_calibration_setup
    from xrd_tools.integrate.stitch_calibration import UnverifiedXuCalibrationPair, xu_partner_path

    if type(refinement) is not bool:
        raise TypeError("RSM calibration refinement must be an exact bool")
    root, named = rsm_calibration_project_file(locator, project_root=project_root)
    try:
        setup = read_calibration_setup(named, root, purpose="xu")
    except (OSError, TypeError, ValueError) as error:
        if expected_content_identity:
            _refuse("RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH", f"Calibration or its XU partner changed: {error}")
        if isinstance(error, UnverifiedXuCalibrationPair):
            candidate = xu_partner_path(named)
            if error.partner_present:
                _refuse(
                    "RSM_CALIBRATION_UNSUPPORTED",
                    f"{named.name} needs a verified xrayutilities partner. Select {candidate.name} directly "
                    "or save a verified pair from Calibrate.",
                )
            _refuse(
                "RSM_CALIBRATION_UNSUPPORTED",
                f"{named.name} has no xrayutilities partner ({candidate.name}). Save the calibration again from Calibrate.",
            )
        _refuse("RSM_CALIBRATION_UNSUPPORTED", f"{named.name}: {error}")
    check_rsm_calibration_identity(setup.content_identity, expected_content_identity)
    instrument = setup.instrument
    if instrument is not None and instrument.geometry not in ("psic", "fourc"):
        _refuse("RSM_CALIBRATION_UNSUPPORTED",
                f"Calibration records a {instrument.geometry} instrument; RSM needs psic's six circles or fourc's four")
    calibration = setup.xu_receipt
    motors = calibration.projection.value["acquisition"]["source_motors"]
    if instrument is not None and instrument.geometry == "fourc":
        moving = tuple(role for role, motor in motors.items() if motor is not None)
        held = tuple(role for role, motor in motors.items() if motor is None)
        mismatch = instrument.arm_mismatch(moving, held)
        if mismatch:
            _refuse("RSM_CALIBRATION_UNSUPPORTED", mismatch)
        arm_role = instrument.as_psic()["tth"]
        motor = instrument.motor("tth")
        if motors[arm_role] != motor:
            _refuse("RSM_CALIBRATION_UNSUPPORTED",
                    f"Calibration instrument names tth as {motor!r}, but its XU arm binds {motors[arm_role]!r}")
        record = json.dumps(instrument.to_record(), sort_keys=True, separators=(",", ":"))
        aliases = instrument.motors
    else:
        if any(motor is None for motor in motors.values()):
            _refuse(
                "RSM_CALIBRATION_UNSUPPORTED",
                f"{setup.asset_path.name} is a single 2θ arm (one detector circle held at zero); RSM needs psic's two",
            )
        partner_provenance = setup.partner_provenance if setup.partner_path is not None else setup.provenance
        partner_instrument = partner_provenance.get("instrument_geometry")
        record = _calibration_instrument_record(partner_instrument)
        aliases = _rsm_calibration_motor_aliases(setup, partner_instrument)
    fingerprint = analysis_canonical_fingerprint(
        "rsm-calibration-geometry-receipt-v1",
        (calibration.fingerprint, calibration.semantic_fingerprint, calibration.raw_sha256, refinement,
         setup.content_identity, record),
    )
    return RSMCalibrationGeometryReceipt(
        calibration,
        calibration.project_root,
        calibration.lexical_relative_path,
        calibration.resolved_relative_path,
        calibration.byte_count,
        calibration.raw_sha256,
        calibration.semantic_fingerprint,
        fingerprint,
        setup,
        aliases,
        refinement,
        record,
        _claim=_CALIBRATION_FACTORY,
    )


def _rsm_calibration_motor_aliases(setup: CalibrationSetup, partner_instrument) -> tuple[tuple[str, str], ...]:
    """Project only recorded names and check roles also bound by the XU arm."""
    from xrd_tools.integrate.calibration_setup import SETUP_KEY

    origin = setup.origins.get("instrument")
    if origin == "authored":
        instrument = setup.record[SETUP_KEY]["instrument"]
    elif origin == "primary_provenance":
        instrument = setup.provenance["instrument_geometry"]
    else:
        instrument = partner_instrument
    arm = dict(setup.source_motors)
    for source in (instrument, partner_instrument):
        if source is None:
            continue
        for role, name in source.get("motors", {}).items():
            if role in arm and arm[role] != name:
                _refuse(
                    "RSM_CALIBRATION_UNSUPPORTED",
                    f"Calibration instrument names {role} as {name!r}, but its XU arm binds {arm[role]!r}",
                )
    aliases = {**({} if instrument is None else instrument.get("motors", {})), **arm}
    return tuple((role, aliases[role]) for role in _PSIC_ROLES if role in aliases)


def check_rsm_calibration_identity(actual, expected):
    """Require exactly the calibration files admitted by a captured form."""
    if not expected or actual == expected:
        return
    current, required = dict(actual), dict(expected)
    names = {
        "primary": "Calibration primary",
        "primary_provenance": "Calibration primary provenance",
        "partner": "Calibration XU partner",
        "partner_provenance": "Calibration XU partner provenance",
    }
    missing = next((role for role, digest in expected if role not in current or current[role] != digest), None)
    role = missing or next((role for role, _ in actual if role not in required), None)
    _refuse("RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH",
            f"{names.get(role, 'Calibration binding')} changed since setup capture")


def _calibration_instrument_record(record) -> str | None:
    """The instrument record a calibration carries (the calibration window saves its ``InstrumentGeometry``
    in the partner's provenance, ``<name>.xu.json.provenance.json``) as canonical JSON; None when the calibration
    records none (an older save). A record that is not a psic instrument, or a provenance that cannot be read, is
    refused: RSM's circle directions come from it (decision 2)."""
    from xrd_tools.session.instrument import InstrumentGeometry

    if record is None:
        return None
    try:
        geometry = InstrumentGeometry.from_record(record)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        _refuse("RSM_CALIBRATION_UNSUPPORTED", f"XU instrument record cannot be read ({error})")
    if geometry.geometry != "psic":
        _refuse("RSM_CALIBRATION_UNSUPPORTED",
                f"XU provenance records a {geometry.geometry} instrument; RSM needs psic's six circles")
    return json.dumps(geometry.to_record(), sort_keys=True, separators=(",", ":"))


def revalidate_rsm_geometry_source(receipt) -> bytes:
    """Revalidate whichever geometry source a request binds (asset or calibration partner, with the instrument
    record its provenance carries)."""

    if type(receipt) is RSMCalibrationGeometryReceipt:
        from xrd_tools.analysis.xu_stitch_calibration import revalidate_xu_stitch_calibration
        from xrd_tools.integrate.calibration_setup import revalidate_calibration_setup

        try:
            revalidate_calibration_setup(receipt.setup)
            return revalidate_xu_stitch_calibration(receipt.calibration)
        except (OSError, ValueError) as error:
            _refuse("RSM_GEOMETRY_ASSET_IDENTITY_MISMATCH", str(error))
    return revalidate_rsm_geometry_asset(receipt)


def _raw_frame_pixel(orientation, raw_shape: tuple[int, int], point: tuple[float, float]) -> tuple[float, float]:
    """A turned-frame pixel coordinate in the raw frame. ``orientation`` turns a raw array into the partner's
    frame; it permutes and reverses indices, so the map is affine with coefficients 0 and ±1 (exact for whole
    pixels, within an ulp otherwise)."""

    import numpy as np

    rows, columns = (np.indices(raw_shape).astype(np.float64))
    turned_rows, turned_columns = orientation.apply(rows), orientation.apply(columns)
    i, j = float(point[0]), float(point[1])
    raw = []
    for grid in (turned_rows, turned_columns):
        origin = float(grid[0, 0])
        raw.append(origin + float(grid[1, 0] - origin) * i + float(grid[0, 1] - origin) * j)
    return raw[0], raw[1]


_CAMERA_VECTORS = {"x+": (1.0, 0.0, 0.0), "x-": (-1.0, 0.0, 0.0), "z+": (0.0, 0.0, 1.0), "z-": (0.0, 0.0, -1.0)}


def _raw_tiltazimuth(turned_camera, raw_camera, azimuth_deg: float, beam) -> float:
    """xrayutilities' ``tiltazimuth`` for the raw camera, given the turned camera's. The tilt vector lies in the
    detector plane at ``azimuth`` from the rows' direction toward the columns'; re-expressed in the raw camera's
    directions, plus 180° when the raw camera is mirrored against the turned one. ``detrot`` and ``tilt`` carry
    over unchanged. Found and pinned for all 8 cameras against xrayutilities itself (S3b probe 1: within 2.7e-13
    Å⁻¹; row E)."""

    import numpy as np

    if tuple(raw_camera) == tuple(turned_camera):
        return float(azimuth_deg)
    rows_t, columns_t = (np.array(_CAMERA_VECTORS[axis]) for axis in turned_camera)
    rows_r, columns_r = (np.array(_CAMERA_VECTORS[axis]) for axis in raw_camera)
    angle = math.radians(float(azimuth_deg))
    vector = math.cos(angle) * rows_t + math.sin(angle) * columns_t
    raw = math.degrees(math.atan2(float(vector @ columns_r), float(vector @ rows_r)))
    beam = np.asarray(beam, dtype=np.float64)
    handed = lambda first, second: np.sign(np.linalg.det(np.array([first, second, beam])))
    if handed(rows_r, columns_r) != handed(rows_t, columns_t):
        raw += 180.0
    return raw % 360.0


def rsm_calibration_detector(receipt) -> str | None:
    """The validated calibration's pyFAI detector name; unknown for the canonical asset."""
    if type(receipt) is not RSMCalibrationGeometryReceipt:
        return None
    return receipt.calibration.projection.value["detector"].get("detector_factory_name")


def rsm_calibration_raw_frame(
    locator: str | Path, *, project_root: str | Path,
) -> tuple[int, int] | None:
    """Return a detector-frame hint from the shared reader, even before pair publication."""
    from xrd_tools.integrate.calibration_setup import read_calibration_setup

    root = Path(project_root).expanduser()
    named = root / Path(locator).expanduser()
    try:
        setup = read_calibration_setup(named, root, purpose="xu")
    except (OSError, ValueError, TypeError):
        try:
            setup = read_calibration_setup(named, root)
        except (OSError, ValueError, TypeError):
            return None
    shape = None if setup.detector is None else setup.detector.raw_shape
    return shape if shape is not None and min(shape) >= 2 else None


def stitch_calibration_raw_frame(
    path: str | Path, *, project_root: str | Path, xu: bool, rotation: int,
) -> tuple[int, int] | None:
    """Use the calibration and camera that the selected Stitch backend will read."""
    from xrd_tools.integrate.stitch_calibration import xu_calibration_path

    named = Path(os.path.abspath(Path(path).expanduser()))  # as the Stitch form resolves Calibration
    if xu:
        try:
            partner = xu_calibration_path(named, project_root)
        except (OSError, ValueError):
            pass
        else:
            shape = _xu_record_raw_frame(partner, project_root)
            if shape is not None:
                return shape
    return _pyfai_record_raw_frame(named, rotation=None if xu else rotation)


def _xu_record_raw_frame(path, project_root):
    from xrd_tools.analysis.xu_stitch_calibration import XuStitchCalibrationInput, capture_xu_stitch_calibration

    try:
        value = capture_xu_stitch_calibration(
            XuStitchCalibrationInput(path), project_root=project_root,
        ).projection.value
        rows, columns = value["detector"]["shape"]
        if _partner_orientation(value["acquisition"]).swaps_axes:
            rows, columns = columns, rows
        return (rows, columns) if min(rows, columns) >= 2 else None
    except (ImportError, OSError, ValueError, TypeError, LookupError):
        return None  # a hint only: Preview and Run keep the partner's own refusals


def _pyfai_record_raw_frame(path: Path, *, rotation: int | None = None) -> tuple[int, int] | None:
    """Read the configured detector's frame and invert its recorded or selected camera turn."""
    from xrd_tools.core.geometry.stacked_arm import TURNED_DETECTOR_KEY, checked_turned_detector

    try:
        if path.suffix.lower() != ".json" or path.stat().st_size > 1 << 20:
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, Mapping):
            return None
        name, config = record.get("detector"), record.get("detector_config", {})
        if (not isinstance(name, str) or not name.strip() or any(mark in name for mark in ("\0", "/", "\\", ":"))
                or Path(name).is_file() or not isinstance(config, dict)):
            return None
        turned = checked_turned_detector(record.get(TURNED_DETECTOR_KEY))
        from pyFAI.detectors import detector_factory

        config = {key: value for key, value in config.items() if key in {"binning", "orientation", "max_shape"}}
        if "binning" in config:
            binning = config["binning"]
            if (not isinstance(binning, list) or len(binning) != 2
                    or any(type(scale) is not int or scale <= 0 for scale in binning)):
                return None
        if "max_shape" in config:
            config["max_shape"] = tuple(config["max_shape"])
        rows, columns = (int(size) for size in detector_factory(name, config=config).shape)
    except (ImportError, OSError, TypeError, ValueError, RuntimeError, ArithmeticError, LookupError):
        return None
    if turned is not None:
        rotation = turned["image_rotation"]
    elif rotation is None:
        # Old window saves recorded the camera in the sidecar, before the detector turn marker existed.
        provenance = path.with_suffix(path.suffix + ".provenance.json")
        try:
            if provenance.stat().st_size <= 1 << 20:
                value = json.loads(provenance.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    rotation = value.get("image_rotation")
        except (OSError, ValueError):
            pass
    if rotation in (90, 270):
        rows, columns = columns, rows
    return (rows, columns) if min(rows, columns) >= 2 else None


def rsm_calibration_detector_mask(receipt) -> np.ndarray | None:
    """The calibrated detector's own mask (module gaps) in the raw frame RSM reads, read-only: Stitch's rebuild
    (``calibration_detector_mask``: pyFAI's detector from the partner, its count and digest checked), mapped back
    by the inverse turn. None for the canonical asset, which names no detector, or a detector without one."""
    if type(receipt) is not RSMCalibrationGeometryReceipt:
        return None
    from xrd_tools.analysis.stitch_native import calibration_detector_mask

    value = receipt.calibration.projection.value
    try:
        turned = calibration_detector_mask(value)
    except ValueError as error:
        _refuse("RSM_CALIBRATION_UNSUPPORTED", str(error))
    if turned is None:
        return None
    raw = _partner_orientation(value["acquisition"]).unapply(turned)
    raw.setflags(write=False)
    return raw


def _partner_orientation(acquisition):
    """The turn from the raw frame to the partner's (``image_rotation_quarter_turns``, ``image_flip``)."""
    from xrd_tools.core.geometry.diffractometer import ImageOrientation

    return ImageOrientation(rotation=90 * int(acquisition["image_rotation_quarter_turns"]),
                            flip_horizontal=bool(acquisition.get("image_flip", False)))


def _calibration_arm_corrections(receipt):
    """A refined version-3 calibration's corrections, whose attested pyFAI arm gives RSM's solid angle
    (``EXTENDED_SOLID_ANGLE_POLICY``); None where the untilted formula about the beam pixel applies (the canonical
    asset, the refinement off, or a version-2 partner, which records no arm)."""
    if type(receipt) is not RSMCalibrationGeometryReceipt or not receipt.refinement:
        return None
    from xrd_tools.analysis.xu_stitch_calibration import EXTENDED_SOLID_ANGLE_POLICY
    from xrd_tools.integrate.xu_stitch import _thaw

    corrections = _thaw(receipt.calibration.projection.value["corrections"])
    return corrections if corrections.get("solid_angle_policy") == EXTENDED_SOLID_ANGLE_POLICY else None


def rsm_calibration_solid_angle_source(receipt) -> str:
    """Where RSM's solid angle comes from, in words, for the Preview (``rsm_calibration_solid_angle``'s own rule):
    the refined calibration's arm, or the untilted formula about the beam pixel."""
    if _calibration_arm_corrections(receipt) is not None:
        return "the refined calibration's arm (its mount, as Stitch's weight), the same at every pose"
    return "the untilted formula about the beam pixel"


def rsm_calibration_kind(receipt) -> str | None:
    """What kind of calibration the Calibration row's pair is, in words, for the Preview only: from the captured
    XU provenance, the calibration window's
    ``calibration_kind`` (``direct_beam_not_ring_fitted``: 2 · Rough geometry's distance and beam pixel), else the
    calibrant frames a ring fit used. None for the canonical asset; a pair without a readable provenance says so."""
    if type(receipt) is not RSMCalibrationGeometryReceipt:
        return None
    setup = receipt.setup
    role = "partner_provenance" if setup.partner_path is not None else "primary_provenance"
    if dict(setup.content_identity).get(role) is None:
        return "its kind is not recorded (no provenance beside the pair)"
    value = setup.partner_provenance if setup.partner_path is not None else setup.provenance
    kind = value.get("calibration_kind") if isinstance(value, dict) else None
    if kind == "direct_beam_not_ring_fitted":
        return "direct-beam (rough): the distance and beam pixel, rotations held; not ring-fitted"
    if isinstance(kind, str) and kind:
        return "recorded as " + kind.replace("_", " ")
    frames = value.get("frames") if isinstance(value, dict) else None
    if isinstance(frames, list) and frames:
        rms = value.get("rms_q_A^-1")
        return (f"ring-fitted on {len(frames)} calibrant frame{'s' if len(frames) != 1 else ''}"
                + (f" (RMS |q| {rms:.3g} Å⁻¹)" if isinstance(rms, (int, float)) and not isinstance(rms, bool)
                   else ""))
    return "its kind is not recorded"


def rsm_calibration_solid_angle(receipt) -> np.ndarray | None:
    """The solid-angle weight of a refined version-3 calibration, in the raw frame RSM reads, read-only: Stitch's
    own per-frame weight from the attested pyFAI arm (``_extended_solid_angle``), with the calibrant's sample
    offset at zero as RSM's q takes it, so it is the same at every pose and computed once; then the inverse turn.

    The mount enters through the arm's PONI and distance: pyFAI's relative solid angle is (dist / r)³ about the
    PONI, the perpendicular foot from the sample, and a tilted mount moves that foot off xrayutilities' beam pixel,
    about which the untilted formula is centred (the arm's tilt and roll themselves leave the weight unchanged;
    measured, ``logs/s3c-solid-angle-arm.log``). None (the untilted formula applies): the canonical asset, the
    refinement off, or a version-2 partner, which records no arm."""
    corrections = _calibration_arm_corrections(receipt)
    if corrections is None:
        return None
    from xrd_tools.integrate.xu_stitch import XuStitchScienceRefused, _extended_solid_angle

    value = receipt.calibration.projection.value
    shape = tuple(int(item) for item in value["detector"]["shape"])
    try:
        turned = _extended_solid_angle(corrections, shape, sample_offset=False)(0.0, 0.0)
    except XuStitchScienceRefused as error:
        _refuse("RSM_CALIBRATION_UNSUPPORTED", f"the calibration's solid angle: {error}")
    raw = _partner_orientation(value["acquisition"]).unapply(turned)
    raw.setflags(write=False)
    return raw


def _lower_calibration_geometry(receipt: RSMCalibrationGeometryReceipt) -> RSMEffectiveGeometry:
    """The calibration partner as RSM's raw-frame geometry. The partner describes the image Stitch turns into
    its camera (``STITCH_CAMERA``, by ``image_rotation_quarter_turns`` and ``image_flip``); RSM reads raw images,
    so the raw camera is ``stitch_camera(orientation)`` and the beam pixel, pixel pitch and shape are mapped back
    by the inverse turn. The circles, beam and HXRD references are the partner's own (its detector circles carry
    the window's senses). The distance and pitch are taken as Stitch's xrayutilities backend takes them
    (metres × 1e3), so its q and RSM's agree at the same physical pixel (row E)."""

    from dataclasses import replace

    from xrd_tools.core.geometry.camera import DetectorCamera, stitch_camera, stitch_orientation
    from xrd_tools.core.geometry.diffractometer import Diffractometer, ImageOrientation
    from xrd_tools.core.geometry.pixel_q import DetectorHeader
    from xrd_tools.core.geometry.xu_runtime import (
        XuRuntimeRequirements,
        xu_runtime_requirements_projection,
    )

    revalidate_rsm_geometry_source(receipt)
    value = receipt.calibration.projection.value
    xu_value, detector, acquisition = value["xrayutilities"], value["detector"], value["acquisition"]
    frame = DetectorCamera(*xu_value["camera"])
    orientation = ImageOrientation(
        rotation=90 * int(acquisition["image_rotation_quarter_turns"]),
        flip_horizontal=bool(acquisition.get("image_flip", False)),
    )
    camera = stitch_camera(orientation, frame=frame)
    check = stitch_orientation(camera, frame=frame)  # the turn must be the partner's own
    if (check.rotation, check.flip_horizontal) != (orientation.rotation, orientation.flip_horizontal):
        _refuse("RSM_CALIBRATION_UNSUPPORTED", "the calibration's image turn has no camera")
    turned_shape = tuple(int(item) for item in detector["shape"])
    raw_shape = (turned_shape[1], turned_shape[0]) if orientation.swaps_axes else turned_shape
    if min(raw_shape) < 2:
        _refuse("RSM_CALIBRATION_UNSUPPORTED", "RSM needs a detector at least 2 pixels each way")
    cch1, cch2 = _raw_frame_pixel(
        orientation, raw_shape, (float(detector["cch1_px"]), float(detector["cch2_px"])),
    )
    pitch = (float(detector["pixel1_m"]) * 1e3, float(detector["pixel2_m"]) * 1e3)
    if orientation.swaps_axes:
        pitch = (pitch[1], pitch[0])
    detector_header = DetectorHeader(
        cch1=cch1,
        cch2=cch2,
        pwidth1=pitch[0],
        pwidth2=pitch[1],
        distance=float(detector["distance_m"]) * 1e3,
        Nch1=raw_shape[0],
        Nch2=raw_shape[1],
    )
    instrument = receipt.setup.instrument
    fourc = instrument is not None and instrument.geometry == "fourc"
    scattering_plane = instrument.plane if fourc else None
    beam = tuple(float(item) for item in xu_value["incident_beam"])
    raw_camera = camera.to_xu()
    detector_axes = tuple(xu_value["detector_axes"])
    directions = "psic's standard (the calibration records no instrument)"
    mirror = False
    if fourc:
        diff = Diffractometer.fourc(om="th")
        if scattering_plane == "horizontal":
            if instrument.reversed_circles:
                _refuse("RSM_CALIBRATION_UNSUPPORTED",
                        f"Horizontal fourc cannot map reversed circles: {', '.join(instrument.reversed_circles)}")
            sample = diff.sample_circles
            arm_axis = diff.detector_circles[0]
            fitted_axis = _HORIZONTAL_FOURC_TURN[detector_axes[0]]
            raw_camera = tuple(_HORIZONTAL_FOURC_TURN[axis] for axis in raw_camera)
        else:
            axes = dict(instrument.circle_axes())
            sample = tuple(axes[role] for role in _FOURC_ROLES[:-1])
            arm_axis = axes["tth"]
            fitted_axis = detector_axes[1]
        if fitted_axis != arm_axis:
            _refuse("RSM_CALIBRATION_UNSUPPORTED",
                    f"the calibration's fourc arm turns as {fitted_axis}, but its instrument record needs {arm_axis}")
        diffractometer = replace(diff, sample_circles=sample, detector_circles=(arm_axis,),
                                 r_i=beam, camera=raw_camera)
        directions = ("the calibration's instrument record: fourc, "
                      + ("reversed " + ", ".join(instrument.reversed_circles) if instrument.reversed_circles
                         else "every circle as fourc's standard"))
        if scattering_plane == "horizontal":
            directions += "; horizontal plane, mapped as fourc turned 90° about the beam"
    else:
        diffractometer = replace(
            Diffractometer.psic(
                mu=_PSIC_ROLES[0], eta=_PSIC_ROLES[1], chi=_PSIC_ROLES[2], phi=_PSIC_ROLES[3],
                nu=_PSIC_ROLES[4], del_=_PSIC_ROLES[5],
            ),
            sample_circles=tuple(xu_value["sample_axes"]),
            detector_circles=detector_axes,
            r_i=beam,
            camera=raw_camera,
            hxrd_n=tuple(float(item) for item in xu_value["inplane_reference"]),
            hxrd_q=tuple(float(item) for item in xu_value["surface_normal_reference"]),
            hxrd_geometry=xu_value["geometry"],
        )
    # Decision 2 (the maintainer, 2026-10-01: "Xu provides a way to specify the actual circle directions on the
    # instrument. Shouldn't that be used?"): every circle's direction is the calibration's instrument record's,
    # sample and detector circles alike; the partner's detector circles must already be the record's (its fit was
    # made in them). Without a record, psic's standard directions, as the partner carries them.
    if not fourc and receipt.instrument_record is not None:
        from xrd_tools.session.instrument import InstrumentGeometry

        record = InstrumentGeometry.from_record(json.loads(receipt.instrument_record))
        axes = dict(record.circle_axes())
        sample = tuple(axes[role] for role in _PSIC_ROLES[:4])
        detector_axes = tuple(axes[role] for role in _PSIC_ROLES[4:])
        if detector_axes != tuple(xu_value["detector_axes"]):
            _refuse(
                "RSM_CALIBRATION_UNSUPPORTED",
                f"the calibration's xrayutilities file turns nu and del as {list(xu_value['detector_axes'])} but its "
                f"instrument record as {list(detector_axes)}: save the calibration again with the record",
            )
        diffractometer = replace(diffractometer, sample_circles=sample, detector_circles=detector_axes)
        reversed_roles = [role for role in _PSIC_ROLES if role in record.reversed_circles]
        directions = ("the calibration's instrument record: psic, "
                      + ("every circle as psic's standard" if not reversed_roles
                         else "reversed " + ", ".join(reversed_roles)))
        # A record reversing mu, chi and nu is psic's mirror image (17-2): SPEC's psic model, its orientation
        # reflections' labels and its UB are that image's, so RSM maps through the mirror into SPEC's handedness
        # (the maintainer approved 2026-10-01), with whatever else the record reverses (17-2's phi, for now).
        mirror = record.is_mirror()
        if mirror:
            residual = [role for role in _PSIC_ROLES if role in record.mirror_residual()]
            directions += ("; mapped through the mirror into SPEC's handedness: psic's standard"
                           if not residual else
                           "; mapped through the mirror into SPEC's handedness: psic with "
                           + ", ".join(residual) + " reversed")
    for name in ("qconv_kwargs", "hxrd_kwargs", "ang2q_kwargs"):
        object.__setattr__(
            diffractometer, name, MappingProxyType(dict(getattr(diffractometer, name))),
        )
    # The refinement (the maintainer's decision: used when the fit has one, optional): del/nu zero offsets, as
    # Stitch subtracts them; the mount of a version-3 transfer, its azimuth carried to the raw camera; the energy
    # OFFSET (refined minus recorded), never the energy itself. The calibrant's sample offset is never taken.
    calibration_energy = float(acquisition.get("source_energy_eV", acquisition["energy_eV"]))
    area_mount, angle_offsets, energy_offset = (0.0, 0.0, 0.0), (), 0.0
    if receipt.refinement:
        offsets = acquisition["detector_offsets_deg"]
        if fourc:
            moving = instrument.as_psic()["tth"]
            held = "nu" if moving == "del" else "del"
            if offsets[held] != 0:
                _refuse("RSM_CALIBRATION_UNSUPPORTED", f"the held fourc {held} offset must be zero")
            if detector.get("detrot_deg", 0) or detector.get("tilt_deg", 0):
                _refuse("RSM_CALIBRATION_UNSUPPORTED", "a single fourc arm cannot have a detector mount refinement")
            angle_offsets = (0.0, 0.0, 0.0, float(offsets[moving]))
        else:
            angle_offsets = (0.0, 0.0, 0.0, 0.0, float(offsets["nu"]), float(offsets["del"]))
            if "detrot_deg" in detector:
                area_mount = (
                    float(detector["detrot_deg"]),
                    float(detector["tilt_deg"]),
                    _raw_tiltazimuth(frame.to_xu(), camera.to_xu(), float(detector["tiltazimuth_deg"]),
                                     xu_value["incident_beam"]),
                )
        if "source_energy_eV" in acquisition:
            energy_offset = float(acquisition["energy_eV"]) - float(acquisition["source_energy_eV"])
    image_orientation = ImageOrientation()
    roi = (0, -1, 0, -1)
    requirements = XuRuntimeRequirements()
    identity = (
        receipt.receipt_fingerprint,
        receipt.semantic_fingerprint,
        (receipt.refinement, area_mount, angle_offsets, energy_offset, calibration_energy),
        _effective_diffractometer_value(diffractometer),
        (
            detector_header.cch1,
            detector_header.cch2,
            detector_header.pwidth1,
            detector_header.pwidth2,
            detector_header.distance,
            detector_header.Nch1,
            detector_header.Nch2,
        ),
        roi,
        xu_runtime_requirements_projection(requirements),
    ) + ((("mirror", True),) if mirror else ())  # every other geometry keeps its identity
    if fourc:
        identity += (("scattering_plane", scattering_plane),)
    fingerprint = analysis_canonical_fingerprint(
        "rsm-effective-geometry-calibration-v1", identity
    )
    return RSMEffectiveGeometry(
        receipt.receipt_fingerprint,
        receipt.semantic_fingerprint,
        diffractometer,
        detector_header,
        image_orientation,
        roi,
        requirements,
        fingerprint,
        source="calibration",
        area_mount=area_mount,
        angle_offsets=angle_offsets,
        energy_offset_eV=energy_offset,
        refinement=receipt.refinement,
        calibration_energy_eV=calibration_energy,
        circle_directions=directions,
        mirror=mirror,
        scattering_plane=scattering_plane,
        motor_roles=_FOURC_ROLES if fourc else _PSIC_ROLES,
        _claim=_EFFECTIVE_FACTORY,
    )


def _write_asset(descriptor: int, raw: bytes) -> None:
    view = memoryview(raw)
    offset = 0
    while offset < len(view):
        written = os.write(descriptor, view[offset:])
        if written <= 0:
            raise OSError("geometry asset write made no progress")
        offset += written
    os.fsync(descriptor)


def _install_by_descriptor(project: str, relative: str, raw: bytes) -> None:
    """Create the asset through a dir_fd chain; never unlinks on failure."""
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    descriptors: list[int] = []
    project_parts = Path(project).parts
    filename = Path(relative).parts[-1]
    try:
        current = os.open(project_parts[0], directory_flags)
        descriptors.append(current)
        for part in project_parts[1:] + Path(relative).parts[:-1]:
            try:
                opened = os.open(part, directory_flags, dir_fd=current)
            except FileNotFoundError:
                os.mkdir(part, mode=0o755, dir_fd=current)
                opened = os.open(part, directory_flags, dir_fd=current)
            descriptors.append(opened)
            current = opened
        descriptor = os.open(filename, file_flags, 0o644, dir_fd=current)
        try:
            _write_asset(descriptor, raw)
        finally:
            os.close(descriptor)
        os.fsync(current)
    finally:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass


def _install_by_name(project: str, relative: str, raw: bytes) -> None:
    """The no-dir_fd install: lstat-inspected ancestry, O_EXCL leaf by name.

    Directories cannot be opened or fsynced here, so each ancestor is
    inspected by ``lstat`` instead and only the file itself is synced.
    Like the descriptor walk this never unlinks a leaf it failed to fill,
    with one exception: a by-name open cannot pin where the leaf lands, so
    before any byte is written the created object's final path must name
    the requested entry of the inspected parent directory
    (``created_leaf_misplacement``).  A leaf that landed elsewhere is
    disposed of through the handle that created it, while it is still
    open (``dispose_created_leaf``), and the install refused; a name is
    never unlinked, since by then it may belong to somebody else's file.
    Where the platform cannot delete by descriptor the refusal names the
    empty leaf it leaves behind.
    """
    project_parts = Path(project).parts
    relative_parts = Path(relative).parts
    current = project_parts[0]
    value = os.lstat(current)
    for part in project_parts[1:] + relative_parts[:-1]:
        current = os.path.join(current, part)
        try:
            value = os.lstat(current)
        except FileNotFoundError:
            os.mkdir(current, mode=0o755)
            value = os.lstat(current)
        if _is_link(value) or not stat.S_ISDIR(value.st_mode):
            raise OSError("geometry ancestry is not a plain directory")
    parent_identity = directory_identity(value)
    name = relative_parts[-1]
    descriptor = descriptor_path.create_exclusive_leaf(os.path.join(current, name))
    try:
        misplaced = descriptor_path.created_leaf_misplacement(
            descriptor, parent_identity, name
        )
        if misplaced is None:
            _write_asset(descriptor, raw)
        elif not descriptor_path.dispose_created_leaf(descriptor):
            misplaced = f"{misplaced}; empty leaf left there"
    finally:
        os.close(descriptor)
    if misplaced is not None:
        raise OSError(
            "geometry asset was created outside its inspected directory: "
            + misplaced
        )


def install_canonical_rsm_geometry_asset(
    *, project_root: str | Path
) -> RSMGeometryAssetReceipt:
    request = rsm_geometry_asset_input(CANONICAL_RSM_GEOMETRY_LOCATOR)
    project = _project_path(project_root)
    relative = request.locator
    target = os.path.join(project, relative)
    raw = canonical_rsm_geometry_resource_bytes()
    if os.path.lexists(target):
        try:
            current = capture_rsm_geometry_asset(request, project_root=project)
        except RSMGeometryAssetRefused as error:
            raise RSMGeometryAssetRefused(
                "RSM_GEOMETRY_INSTALL_CONFLICT", "geometry destination conflicts"
            ) from error
        if current.content != raw:
            _refuse("RSM_GEOMETRY_INSTALL_CONFLICT", "geometry bytes conflict")
        return current

    try:
        if _DESCRIPTOR_WALK:
            _install_by_descriptor(project, relative, raw)
        else:
            _install_by_name(project, relative, raw)
    except FileExistsError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_INSTALL_CONFLICT", "geometry destination appeared"
        ) from error
    except OSError as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_INSTALL_FAILED", "geometry could not be installed"
        ) from error
    try:
        receipt = capture_rsm_geometry_asset(request, project_root=project)
    except RSMGeometryAssetRefused as error:
        raise RSMGeometryAssetRefused(
            "RSM_GEOMETRY_INSTALL_FAILED", "installed geometry was not admitted"
        ) from error
    if receipt.content != raw:
        _refuse("RSM_GEOMETRY_INSTALL_FAILED", "installed geometry changed")
    return receipt


__all__ = [
    "CANONICAL_RSM_GEOMETRY_LOCATOR",
    "RSMGeometryAssetInput",
    "RSMGeometryAssetProjection",
    "RSMGeometryAssetReceipt",
    "RSMGeometryAssetRefused",
    "RSMEffectiveGeometry",
    "RSMMemberGeometryBinding",
    "bind_rsm_member_geometry",
    "canonical_rsm_geometry_resource_bytes",
    "capture_rsm_geometry_asset",
    "crop_rsm_effective_geometry",
    "install_canonical_rsm_geometry_asset",
    "lower_rsm_effective_geometry",
    "parse_rsm_geometry_asset_bytes",
    "revalidate_rsm_geometry_asset",
    "rsm_effective_pixel_q_map",
    "rsm_geometry_asset_input",
]
