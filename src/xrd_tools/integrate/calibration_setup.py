"""Read and author Stitch calibration setup without changing either fit format."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from xrd_tools.core.geometry.camera import DetectorCamera, STITCH_CAMERA, stitch_camera, stitch_orientation
from xrd_tools.core.geometry.diffractometer import ImageOrientation
from xrd_tools.core.geometry.stacked_arm import (
    TURNED_DETECTOR_KEY, StackedDetectorArm, checked_turned_detector,
)
from xrd_tools.session.instrument import InstrumentGeometry

if TYPE_CHECKING:
    from xrd_tools.analysis.xu_stitch_calibration import XuStitchCalibrationReceipt


SETUP_KEY = "xdart_setup"
UNSET = object()
_MAX_CALIBRATION_BYTES = 1 << 20
_MAX_PROVENANCE_BYTES = 16 << 20
_SETUP_FIELDS = {"version", "detector", "camera", "instrument", "source_motors", "raw_layout", "mask"}


@dataclass(frozen=True)
class SetupDetector:
    model: str
    raw_shape: tuple[int, int] | None
    raw_pixel_m: tuple[float, float] | None
    binning: tuple[int, int]
    pyfai_orientation: int

    def to_record(self):
        return {
            "model": self.model, "raw_shape": list(self.raw_shape), "raw_pixel_m": list(self.raw_pixel_m),
            "binning": list(self.binning), "pyfai_orientation": self.pyfai_orientation,
        }


@dataclass(frozen=True)
class RawLayout:
    dtype: str
    header_bytes: int

    def __post_init__(self):
        if type(self.dtype) is not str or type(self.header_bytes) is not int or not 0 <= self.header_bytes < 1 << 31:
            raise ValueError("invalid calibration RAW layout")
        try:
            dtype = np.dtype(self.dtype)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid calibration RAW dtype") from error
        if dtype.kind not in "iuf" or dtype.itemsize not in (1, 2, 4, 8):
            raise ValueError("calibration RAW dtype must be a real numeric dtype")
        object.__setattr__(self, "dtype", dtype.str)

    def to_record(self):
        return {"dtype": self.dtype, "header_bytes": self.header_bytes}


@dataclass(frozen=True)
class SetupMask:
    path: Path | None
    sha256: str
    base: str
    locator: str
    problem: str = ""

    def to_record(self):
        return {"base": self.base, "path": self.locator, "sha256": self.sha256}


@dataclass(frozen=True)
class AuthoredCalibrationSetup:
    detector: SetupDetector | None
    camera: DetectorCamera | None
    instrument: InstrumentGeometry | None
    source_motors: tuple[tuple[str, str], ...]
    raw_layout: RawLayout | None
    mask: SetupMask | None
    present: frozenset[str]


@dataclass(frozen=True)
class CalibrationSetup:
    path: Path
    project_root: Path
    purpose: str
    partner_path: Path | None
    bindings: tuple[tuple[Path, str | None], ...]
    content_identity: tuple[tuple[str, str | None], ...]
    detector: SetupDetector | None
    camera: DetectorCamera | None
    native_orientation: ImageOrientation | None
    instrument: InstrumentGeometry | None
    source_motors: tuple[tuple[str, str], ...]
    raw_layout: RawLayout | None
    mask: SetupMask | None
    origins: Mapping[str, str]
    preframe: bool
    warning: str
    partner_problem: str
    _primary: bytes
    _provenance: bytes
    _partner: bytes
    _partner_provenance: bytes
    xu_receipt: XuStitchCalibrationReceipt | None = field(default=None, repr=False, compare=False)

    @property
    def primary_sha256(self):
        return self.content_identity[0][1]

    @property
    def partner_sha256(self):
        return dict(self.content_identity).get("partner") if self.partner_path is not None else None

    @property
    def asset_path(self):
        return (self.partner_path or self.path) if self.purpose == "xu" else self.path

    @property
    def identity(self):
        return (str(self.project_root), str(self.path), self.purpose,
                *(digest for _, digest in self.content_identity))

    @property
    def record(self):
        return _decode(self._primary) if self.path.suffix.casefold() != ".poni" else {}

    @property
    def provenance(self):
        return _decode(self._provenance) if self._provenance else {}

    @property
    def partner_record(self):
        return _decode(self._partner) if self._partner else {}

    @property
    def partner_provenance(self):
        return _decode(self._partner_provenance) if self._partner_provenance else {}


def _decode(raw):
    def pairs(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("calibration JSON contains a duplicate key")
        return value

    def invalid_constant(_value):
        raise ValueError("calibration JSON contains a nonfinite number")

    try:
        value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=invalid_constant)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"invalid calibration JSON ({error})") from error
    if not isinstance(value, dict):
        raise ValueError("calibration JSON must contain an object")
    return value


def _read(path, limit, *, required=False):
    try:
        named = path.lstat()
    except FileNotFoundError:
        if required:
            raise
        return b"", None
    if not stat.S_ISREG(named.st_mode):
        raise ValueError(f"{path.name} must be a regular file")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    if not 0 < len(raw) <= limit:
        raise ValueError(f"{path.name} must be a bounded, nonempty calibration file")
    # Some Windows network shares report different timestamps for the pathname and
    # descriptor. File content is rechecked across the whole setup below.
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) !=
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or (named.st_dev, named.st_ino) != (after.st_dev, after.st_ino)):
        raise ValueError(f"{path.name} changed while reading calibration setup")
    return raw, sha256(raw).hexdigest()


def _sidecar(path):
    return path.with_suffix(path.suffix + ".provenance.json")


def revalidate_calibration_setup(setup: CalibrationSetup):
    """Check the exact set of files consulted by an accepted setup."""
    for (role, _), (path, digest) in zip(setup.content_identity, setup.bindings, strict=True):
        bound = _MAX_PROVENANCE_BYTES if role.endswith("_provenance") else _MAX_CALIBRATION_BYTES
        if _read(path, bound)[1] != digest:
            raise ValueError(f"{path.name} changed since calibration setup capture")


def _pair_values(values, *, integer):
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError("invalid calibration setup detector dimensions")
    if integer:
        if not all(type(item) is int and item > 0 for item in values):
            raise ValueError("invalid calibration setup detector dimensions")
    elif not all(type(item) in (int, float) and math.isfinite(item) and item > 0 for item in values):
        raise ValueError("invalid calibration setup detector pitch")
    return tuple(values)


def _detector_dimensions(model, detector, *, swaps_axes=False):
    shape = tuple(map(int, detector.shape)) if detector.shape is not None else None
    pixel = (float(detector.pixel1), float(detector.pixel2)) if detector.pixel1 and detector.pixel2 else None
    binning = tuple(map(int, detector.binning))
    if swaps_axes:
        shape = None if shape is None else shape[::-1]
        pixel = None if pixel is None else pixel[::-1]
        binning = binning[::-1]
    return SetupDetector(model, shape, pixel, binning, int(detector.orientation))


def _fitted_detector(record, orientation=None):
    from pyFAI.detectors import detector_factory

    model, config = record.get("detector"), record.get("detector_config", {})
    if not isinstance(model, str) or not model or any(c in model for c in "/\\:\0"):
        raise ValueError("invalid calibration detector model")
    turned = checked_turned_detector(record.get(TURNED_DETECTOR_KEY))
    detector = detector_factory(model, config=dict(config))
    return _detector_dimensions(
        turned["detector"] if turned else model, detector,
        swaps_axes=turned is not None or (orientation is not None and orientation.swaps_axes),
    )


def _poni_detector(path, raw):
    from xrd_tools.integrate.calibration import detector_calibration_to_integrator, load_detector_calibration

    calibration = load_detector_calibration(path, data=raw)
    detector = detector_calibration_to_integrator(calibration).detector
    return _detector_dimensions(calibration.poni.detector, detector)


def _checked_detector(value):
    names = {"model", "raw_shape", "raw_pixel_m", "binning", "pyfai_orientation"}
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError("invalid calibration setup detector record")
    model, index = value["model"], value["pyfai_orientation"]
    if type(model) is not str or not model or type(index) is not int or index not in range(1, 5):
        raise ValueError("invalid calibration setup detector model or index orientation")
    return SetupDetector(model, _pair_values(value["raw_shape"], integer=True),
                         _pair_values(value["raw_pixel_m"], integer=False),
                         _pair_values(value["binning"], integer=True), index)


def _fitted_positions(record):
    return tuple(record.get("trans_function", {}).get("pos_names") or record.get("pos_names") or ())


def _motor_mapping(value, positions):
    if (not isinstance(value, dict) or set(value) != set(positions)
            or any(type(motor) is not str or not motor.strip() or motor != motor.strip() for motor in value.values())
            or len(set(value.values())) != len(value)):
        raise ValueError("calibration setup motor mappings must bind all declared positions to distinct motor names")
    return tuple(sorted(value.items()))


def _instrument(value):
    if (not isinstance(value, dict) or set(value) - {"geometry", "motors", "plane", "zeros", "reversed"}
            or not isinstance(value.get("motors", {}), dict)
            or any(type(motor) is not str or not motor.strip() for motor in value.get("motors", {}).values())):
        raise ValueError("invalid calibration setup instrument")
    return InstrumentGeometry.from_record(value)


def instrument_with_fitted_arm_zeros(instrument, arm):
    """Project the fit's actual detector zeros while keeping instrument aliases and sample values."""
    fitted = arm.motor_zeros()
    roles = instrument.as_psic()
    zeros = dict(instrument.zeros)
    for circle in instrument.circles:
        role = roles.get(circle, circle)
        if role in fitted:
            zeros[circle] = fitted[role]
    return replace(instrument, zeros=tuple(zeros.items()))


def calibration_motor_zeros_agree(edited, fitted):
    """Keep the exact fit on a round trip through the instrument editor."""
    return all(
        math.isclose(edited.get(role, 0.), fitted.get(role, 0.), rel_tol=0, abs_tol=1e-9)
        for role in edited.keys() | fitted.keys()
    )


def _instrument_arm(record, mapping, instrument, detector, *, authoring=False):
    """Reconcile fields repeated by an authored instrument and the fitted detector arm."""
    from xrd_tools.core.geometry import Diffractometer
    from xrd_tools.core.geometry.stacked_arm import arm_senses

    diff = Diffractometer.from_pyfai_goniometer(record, source_motors=dict(mapping))
    arm = diff.stacked_arm
    if arm is None:
        return instrument
    arm_motors = (arm.del_motor, arm.nu_motor)
    if arm_motors != instrument.stitch_arm():
        raise ValueError("calibration setup instrument motor mapping disagrees with its fitted arm")
    for role, sense in arm_senses(arm, detector.pyfai_orientation).items():
        if sense != instrument.arm_senses().get(role, 1):
            raise ValueError("calibration setup instrument circle sense disagrees with its fitted arm")
    zeros = dict(instrument.zeros)
    fitted = arm.motor_zeros()
    for circle in zeros:
        role = instrument.as_psic().get(circle, circle)
        if role in fitted:
            if authoring:
                zeros[circle] = fitted[role]
            elif not math.isclose(zeros[circle], fitted[role], abs_tol=1e-9):
                raise ValueError("calibration setup instrument zero disagrees with its fitted arm")
    return replace(instrument, zeros=tuple(zeros.items())) if authoring else instrument


def _mask_locator(base, spelling, root):
    if type(spelling) is not str or not spelling or "\0" in spelling or len(spelling) > 4096:
        raise ValueError("invalid calibration mask path")
    windows = PureWindowsPath(spelling)
    normalized = spelling.replace("\\", "/")
    unix = PurePosixPath(normalized)
    if base == "project":
        if windows.drive or windows.root or unix.is_absolute() or ".." in unix.parts or not unix.parts:
            raise ValueError("calibration mask must be a relative path within the Project")
        return unix.as_posix(), root.joinpath(*unix.parts) if root is not None else None
    if base != "absolute" or not (windows.is_absolute() or PurePosixPath(spelling).is_absolute()):
        raise ValueError("invalid absolute calibration mask path")
    if os.name == "nt":
        return normalized, Path(normalized) if windows.is_absolute() else None
    if windows.drive:
        return normalized, None
    return normalized, Path(normalized)


def _mask_from_record(value, root):
    if not isinstance(value, dict) or set(value) != {"base", "path", "sha256"}:
        raise ValueError("invalid calibration setup mask record")
    digest = value["sha256"]
    if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid calibration setup mask digest")
    base = value["base"]
    locator, path = _mask_locator(base, value["path"], root)
    return SetupMask(path, digest, base, locator)


def capture_setup_mask(path, project_root):
    """Bind an authored mask to its bytes through the existing operation decoder."""
    from xrd_tools.analysis.stitch_native import capture_mask

    root = Path(project_root).expanduser().resolve()
    path = root / Path(path).expanduser()
    receipt = capture_mask(path)
    actual = Path(receipt.resolved_path)
    if actual.is_relative_to(root):
        return SetupMask(path, receipt.sha256, "project", actual.relative_to(root).as_posix())
    if path.is_relative_to(root):
        raise ValueError("calibration mask resolves outside the Project")
    return SetupMask(path, receipt.sha256, "absolute", actual.as_posix())


def _admit_mask(mask, root, shape):
    from xrd_tools.analysis.stitch_native import capture_mask

    if mask is None:
        return None
    try:
        if mask.path is None:
            raise ValueError("absolute path belongs to another filesystem")
        if mask.base == "project" and not mask.path.resolve().is_relative_to(root):
            raise ValueError("path resolves outside the Project")
        receipt = capture_mask(mask.path)
        if mask.sha256 != receipt.sha256:
            raise ValueError("mask bytes do not match the setup digest")
        if shape is not None and receipt.shape != shape:
            raise ValueError(f"mask shape {receipt.shape} differs from the calibrated RAW frame {shape}")
    except (OSError, ValueError, RuntimeError, TypeError, EOFError) as error:
        return replace(mask, problem=f"Calibration mask {mask.locator} unavailable: {error}")
    return mask


def parse_authored_setup(record, *, project_root=None):
    """Validate an additive version-1 setup against the primary fit's known facts."""
    if SETUP_KEY not in record:
        return None
    value = record[SETUP_KEY]
    if not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] != 1:
        raise ValueError("unsupported calibration setup version")
    if set(value) - _SETUP_FIELDS:
        raise ValueError("invalid calibration setup: unknown version-1 fields")
    camera = None
    detector = None
    if "camera" in value:
        axes = value["camera"]
        if not isinstance(axes, dict) or set(axes) != {"rows", "columns"}:
            raise ValueError("invalid calibration setup camera")
        camera = DetectorCamera(**axes)
        orientation = stitch_orientation(camera)
        turned = checked_turned_detector(record.get(TURNED_DETECTOR_KEY))
        if turned is not None and (turned["image_rotation"], turned["image_flip"]) != (
                orientation.rotation, orientation.flip_horizontal):
            raise ValueError("calibration setup camera contradicts the fitted detector turn")
    if "detector" in value:
        detector = _checked_detector(value["detector"])
        fitted = _fitted_detector(record)
        if (detector.model.casefold() != fitted.model.casefold() or detector.raw_shape != fitted.raw_shape
                or detector.binning != fitted.binning or detector.pyfai_orientation != fitted.pyfai_orientation
                or fitted.raw_pixel_m is None or not all(
                    math.isclose(a, b, rel_tol=1e-8) for a, b in zip(detector.raw_pixel_m, fitted.raw_pixel_m))):
            raise ValueError("calibration setup detector disagrees with the fitted geometry")
    mapping = _motor_mapping(value["source_motors"], _fitted_positions(record)) if "source_motors" in value else ()
    instrument = _instrument(value["instrument"]) if "instrument" in value else None
    if instrument is not None and mapping:
        _instrument_arm(record, mapping, instrument, detector or _fitted_detector(record))
    layout = value.get("raw_layout")
    if layout is not None and (not isinstance(layout, dict) or set(layout) != {"dtype", "header_bytes"}):
        raise ValueError("invalid calibration setup RAW layout")
    return AuthoredCalibrationSetup(
        detector, camera, instrument, mapping, RawLayout(**layout) if layout is not None else None,
        _mask_from_record(value["mask"], project_root) if value.get("mask") is not None else None,
        frozenset(value),
    )


def _recorded_orientation(record):
    if "image_rotation" not in record:
        return None
    turn, flip = record["image_rotation"], record.get("image_flip", False)
    if type(turn) is not int or turn not in (0, 90, 180, 270) or type(flip) is not bool:
        raise ValueError("invalid calibration provenance camera transform")
    return ImageOrientation(rotation=turn, flip_horizontal=flip)


def _raw_layout(provenance, shape):
    """Only infer defaults for a uniform set of genuinely headerless RAW source frames."""
    frames = provenance.get("frames", [])
    if not isinstance(frames, list) or not frames or shape is None:
        return None
    refine = provenance.get("automatic_refinement") or {}
    if not isinstance(refine, dict):
        return None
    automatic_source = refine.get("source", {})
    if not isinstance(automatic_source, dict):
        return None
    layouts = set()
    for frame in frames:
        if not isinstance(frame, dict) or not isinstance(frame.get("raw_path"), str):
            return None
        if Path(frame["raw_path"]).suffix.casefold() != ".raw" or frame.get("point_images"):
            return None
        entry = frame.get("source_options", {})
        if not isinstance(entry, dict):
            return None
        source = entry.get("options") or automatic_source.get("options", {})
        if not isinstance(source, dict) or "point_images" in source:
            return None  # One member locator does not establish a grouped input's layout.
        decoding = source.get("read_image_kwargs", source)
        if not isinstance(decoding, dict):
            return None
        frame_shape = decoding.get("detector_shape", ())
        if (not isinstance(frame_shape, (tuple, list)) or tuple(frame_shape) != shape
                or not {"raw_dtype", "raw_header_skip"} <= decoding.keys()):
            return None
        layouts.add(RawLayout(decoding["raw_dtype"], decoding["raw_header_skip"]))
    return next(iter(layouts)) if len(layouts) == 1 else None


def setup_record_for_fit(record, provenance, *, mask=None):
    """Project the exact geometry and decoding facts of an authored fit."""
    detector = _fitted_detector(record)
    if detector.raw_shape is None or detector.raw_pixel_m is None:
        raise ValueError("the fitted detector has no known dimensions or pixel pitch")
    orientation = _recorded_orientation(provenance)
    if orientation is None:
        raise ValueError("the fitted camera has no recorded transform")
    camera = stitch_camera(orientation)
    mapping = _motor_mapping(provenance["source_motors"], _fitted_positions(record))
    layout = _raw_layout(provenance, detector.raw_shape)
    setup = {
        "version": 1, "detector": detector.to_record(), "camera": {"rows": camera.rows, "columns": camera.columns},
        "source_motors": dict(mapping), "raw_layout": layout.to_record() if layout is not None else None,
        "mask": mask.to_record() if mask is not None else None,
    }
    if provenance.get("instrument_geometry") is not None:
        instrument = _instrument(provenance["instrument_geometry"])
        setup["instrument"] = _instrument_arm(record, mapping, instrument, detector, authoring=True).to_record()
    parse_authored_setup(dict(record, xdart_setup=setup))
    return setup


def _xu_orientation(asset):
    acquisition = asset["acquisition"]
    frame = DetectorCamera(*asset["xrayutilities"]["camera"])
    turn = ImageOrientation(rotation=90 * acquisition["image_rotation_quarter_turns"],
                            flip_horizontal=acquisition.get("image_flip", False))
    return frame, turn


def _xu_detector(asset, turn):
    detector = asset["detector"]
    shape = tuple(detector["shape"])
    pitch = (detector["pixel1_m"], detector["pixel2_m"])
    config = detector.get("detector_config", {})
    binning = tuple(config.get("binning", (1, 1)))
    if turn.swaps_axes:
        shape, pitch, binning = shape[::-1], pitch[::-1], binning[::-1]
    return SetupDetector(detector["detector_factory_name"], shape, pitch, binning,
                         config.get("orientation", 3))


def _partner_motors(record, asset):
    from xrd_tools.core.geometry import Diffractometer

    positions = _fitted_positions(record)
    fitted = Diffractometer.from_pyfai_goniometer(record, source_motors={p: p for p in positions})
    arm = fitted.stacked_arm
    if arm is None:
        return ()
    roles = {arm.del_motor: "del", arm.nu_motor: "nu"}
    motors = asset["acquisition"]["source_motors"]
    if all(position in roles and motors.get(roles[position]) is not None for position in positions):
        return _motor_mapping({position: motors[roles[position]] for position in positions}, positions)
    return ()


def _native_camera(authored, primary, provenance, partner):
    turn = _recorded_orientation(provenance)
    if partner is not None:
        frame, xu_turn = _xu_orientation(partner)
        if frame != STITCH_CAMERA:
            if authored is not None and authored.camera is not None:
                raise ValueError("calibration setup camera contradicts the paired pre-frame fit")
            if turn is not None and turn != xu_turn:
                raise ValueError("primary and paired calibration camera transforms disagree")
            return None, turn or xu_turn, True, "preframe", (
                f"Pre-frame calibration: confirm native image turn {(turn or xu_turn).rotation}°"
                f"{' with horizontal flip' if (turn or xu_turn).flip_horizontal else ''} before science. "
                "Recalibrate to establish the current camera frame."
            )
        if (turn is not None and turn != xu_turn
                or authored is not None and authored.camera is not None
                and stitch_orientation(authored.camera) != xu_turn):
            raise ValueError("primary and paired calibration camera transforms disagree")
    turned = checked_turned_detector(primary.get(TURNED_DETECTOR_KEY))
    if authored is not None and authored.camera is not None:
        return authored.camera, stitch_orientation(authored.camera), False, "authored", ""
    if turned is not None:
        fit_turn = _recorded_orientation(turned)
        if turn is not None and turn != fit_turn:
            raise ValueError("calibration provenance camera disagrees with the fitted detector turn")
        return stitch_camera(fit_turn), fit_turn, False, "fit", ""
    if partner is not None:
        return stitch_camera(xu_turn, frame=frame), xu_turn, False, "partner", ""
    if turn is not None:
        return None, turn, False, "primary_provenance", "Recorded image turn; physical camera frame is unverified."
    return None, None, False, "local", "Calibration does not record a camera; the local camera is unverified."


def _legacy_value(key, authored, provenance, partner_provenance):
    if authored is not None and getattr(authored, key):
        return getattr(authored, key), "authored"
    provenance_key = "instrument_geometry" if key == "instrument" else key
    if provenance_key in provenance:
        return provenance[provenance_key], "primary_provenance"
    if key == "instrument" and provenance_key in partner_provenance:
        return partner_provenance[provenance_key], "partner_provenance"
    return None, "local"


def read_calibration_setup(path, project_root, *, purpose="native"):
    """Return bounded fit facts and defaults from one revalidated byte snapshot."""
    from xrd_tools.analysis.stitch_operation import _json_mapping
    from xrd_tools.analysis.xu_stitch_calibration import (
        XuStitchCalibrationInput, capture_xu_stitch_calibration, parse_xu_stitch_calibration_bytes,
    )
    from xrd_tools.integrate.stitch_calibration import UnverifiedXuCalibrationPair, check_xu_pair_pins, xu_partner_path

    if purpose not in ("native", "xu"):
        raise ValueError("invalid calibration setup purpose")
    root = Path(project_root).expanduser().resolve()
    given = root / Path(path).expanduser()
    if given.is_symlink():
        raise ValueError("calibration must be a non-symlink file")
    path = given.resolve()
    primary_raw, primary_sha = _read(path, _MAX_CALIBRATION_BYTES, required=True)
    poni = path.suffix.casefold() == ".poni"
    primary = {} if poni else _decode(primary_raw)
    pyfai = "trans_function" in primary
    if pyfai:
        primary = _json_mapping(primary_raw)
    if not poni and not pyfai and purpose == "native":
        raise ValueError("select a pyFAI goniometer calibration or PONI for the native backend")
    provenance_path = _sidecar(path)
    provenance_raw, provenance_sha = _read(provenance_path, _MAX_PROVENANCE_BYTES)
    provenance = _decode(provenance_raw) if provenance_raw else {}
    named = [("primary", path, primary_sha, _MAX_CALIBRATION_BYTES),
             ("primary_provenance", provenance_path, provenance_sha, _MAX_PROVENANCE_BYTES)]
    partner, partner_path, partner_digest, partner_problem = None, None, None, ""
    partner_raw, partner_provenance_raw, partner_provenance = b"", b"", {}
    xu_receipt = None
    if pyfai:
        candidate = xu_partner_path(path)
        candidate_sidecar = _sidecar(candidate)
        companion, digest = _read(candidate, _MAX_CALIBRATION_BYTES)
        sidecar, sidecar_digest = _read(candidate_sidecar, _MAX_PROVENANCE_BYTES)
        named.extend((("partner", candidate, digest, _MAX_CALIBRATION_BYTES),
                      ("partner_provenance", candidate_sidecar, sidecar_digest, _MAX_PROVENANCE_BYTES)))
        if digest is not None or sidecar_digest is not None or purpose == "xu":
            try:
                try:
                    pins = _decode(sidecar) if sidecar else {}
                except ValueError as error:
                    raise UnverifiedXuCalibrationPair(str(error), partner_present=digest is not None) from error
                check_xu_pair_pins(path, candidate, pins, primary_sha, digest)
                if purpose == "native":
                    partner = parse_xu_stitch_calibration_bytes(companion).value
                partner_path, partner_raw, partner_digest = candidate, companion, digest
                partner_provenance_raw = sidecar
                partner_provenance = pins
            except (OSError, ValueError, TypeError) as error:
                if purpose == "xu":
                    raise
                partner_problem = str(error)
    authored = parse_authored_setup(primary, project_root=root) if pyfai else None
    shape = None
    detector, instrument, orientation, camera, mapping = None, None, None, None, ()
    preframe, warning = False, ""
    origins = {}
    if pyfai or purpose == "xu":
        instrument, origins["instrument"] = _legacy_value("instrument", authored, provenance, partner_provenance)
        if instrument is not None and not isinstance(instrument, InstrumentGeometry):
            instrument = _instrument(instrument)
        if purpose == "xu":
            xu_receipt = capture_xu_stitch_calibration(
                XuStitchCalibrationInput(partner_path or path), project_root=root,
            )
            if xu_receipt.raw_sha256 != (partner_digest if pyfai else primary_sha):
                raise ValueError("xrayutilities calibration changed during setup capture")
            asset = xu_receipt.projection.value
            frame, orientation = _xu_orientation(asset)
            camera, detector = stitch_camera(orientation, frame=frame), _xu_detector(asset, orientation)
            if authored is not None:
                if authored.camera is not None and authored.camera != camera:
                    raise ValueError("authored camera disagrees with the paired xrayutilities calibration")
                if authored.detector is not None and authored.detector.raw_shape != detector.raw_shape:
                    raise ValueError("authored detector shape disagrees with the paired xrayutilities calibration")
            mapping = tuple(sorted((key, value) for key, value in asset["acquisition"]["source_motors"].items()
                                   if value is not None))
            origins.update(camera="partner" if pyfai else "asset", detector="partner" if pyfai else "asset",
                           source_motors="partner" if pyfai else "asset")
        else:
            camera, orientation, preframe, origins["camera"], warning = _native_camera(
                authored, primary, provenance, partner)
            detector = _fitted_detector(primary, orientation)
            if authored is not None and authored.detector is not None:
                detector = authored.detector
                origins["detector"] = "authored"
            else:
                origins["detector"] = "fit"
            mapping, origins["source_motors"] = _legacy_value("source_motors", authored, provenance, {})
            if isinstance(mapping, dict):
                mapping = _motor_mapping(mapping, _fitted_positions(primary))
            if not mapping and partner is not None:
                mapping = _partner_motors(primary, partner)
                if mapping:
                    origins["source_motors"] = "partner"
            mapping = mapping or ()
            if instrument is not None:
                # The numerical fit owns the final motor zeros. An instrument can omit them or legacy
                # provenance can contain its starting values.
                motor_for = dict(mapping) or {name: name for name in _fitted_positions(primary)}
                arm = StackedDetectorArm.from_pyfai_goniometer(primary, motor_for)
                if arm is not None:
                    instrument = instrument_with_fitted_arm_zeros(instrument, arm)
        shape = detector.raw_shape
    elif poni:
        detector = _poni_detector(path, primary_raw)
        origins["detector"] = "fit"

    if authored is not None and "raw_layout" in authored.present:
        layout = authored.raw_layout
        origins["raw_layout"] = "authored" if layout is not None else "authored_unset"
    else:
        layout = _raw_layout(provenance, shape)
        origins["raw_layout"] = "primary_provenance" if layout is not None else "local"
    mask = _admit_mask(authored.mask, root, shape) if authored is not None else None
    origins["mask"] = ("authored" if mask is not None else "authored_unset"
                       if authored is not None and "mask" in authored.present else "local")
    for _, locator, digest, bound in named:
        if _read(locator, bound)[1] != digest:
            raise ValueError(f"{locator.name} changed during calibration setup capture")
    return CalibrationSetup(
        path, root, purpose, partner_path,
        tuple((locator, digest) for _, locator, digest, _ in named),
        tuple((role, digest) for role, _, digest, _ in named),
        detector, camera, orientation, instrument, mapping, layout, mask, MappingProxyType(origins),
        preframe, warning, partner_problem, primary_raw, provenance_raw, partner_raw, partner_provenance_raw, xu_receipt,
    )


def validate_calibration_motor_aliases(setup, mapping):
    """Allow renames to unused names while keeping the fit's detector roles distinct."""
    original = dict(setup.source_motors)
    mapping = dict(mapping)
    used = set(original.values())
    if setup.instrument is not None:
        used.update(setup.instrument.motor(circle) for circle in setup.instrument.circles)
    for position in original.keys() & mapping.keys():
        motor = mapping[position]
        if motor != original[position] and motor in used:
            raise ValueError(f"Motor {motor!r} already belongs to another calibrated circle")


def _descriptive_instrument(setup, record, mapping, instrument):
    from xrd_tools.core.geometry import Diffractometer

    original = setup.instrument
    if original is None:
        if instrument is not None:
            raise ValueError("the original fit does not establish an instrument to edit descriptively")
        return None
    # Alias changes preserve the actual role computed by the original geometry.
    before = dict(setup.source_motors)
    if before:
        fit = Diffractometer.from_pyfai_goniometer(record, source_motors=before)
        arm = fit.stacked_arm
        if arm is not None:
            edited = dict(mapping)
            renamed = {name: edited[position] for position, name in before.items()}
            original = replace(original, motors=tuple(
                (circle, renamed.get(motor, motor) if original.role(circle) == "detector" else motor)
                for circle, motor in original.motors
            ))
    if instrument is not None:
        if ((instrument.geometry, instrument.plane, instrument.reversed_circles) !=
                (original.geometry, original.plane, original.reversed_circles)
                or not calibration_motor_zeros_agree(dict(instrument.zeros), dict(original.zeros))):
            raise ValueError("changes to the fitted instrument require a new calibration")
        if instrument.stitch_arm() != original.stitch_arm():
            raise ValueError("a descriptive calibration copy must retain the fitted detector circle roles")
        used = {geometry.motor(circle) for geometry in (setup.instrument, original) for circle in geometry.circles}
        names = [instrument.motor(circle) for circle in instrument.circles]
        for circle, motor in zip(instrument.circles, names, strict=True):
            if motor != original.motor(circle) and (motor in used or names.count(motor) > 1):
                raise ValueError(f"Motor {motor!r} already belongs to another calibrated circle")
        return replace(instrument, zeros=original.zeros)
    return original


def _binding_role_aliases(record, old_mapping, new_mapping):
    from xrd_tools.core.geometry import Diffractometer

    positions = _fitted_positions(record)
    old = dict(old_mapping) or {position: position for position in positions}
    fit = Diffractometer.from_pyfai_goniometer(record, source_motors=old)
    arm = fit.stacked_arm
    if arm is None:
        raise ValueError("this fitted arm cannot safely rebind a paired xrayutilities calibration")
    edited = dict(new_mapping)
    by_alias = {alias: edited[position] for position, alias in old.items()}
    return {role: by_alias[motor] if motor is not None else None
            for role, motor in (("del", arm.del_motor), ("nu", arm.nu_motor))}


def save_descriptive_calibration(
    source, path, *, project_root, expected_identity=None, source_motors=None, instrument=None,
    raw_layout=UNSET, mask_path=UNSET, native_only=False, cancelled=None,
):
    """Copy a fitted calibration with changed application defaults and exact fitted geometry."""
    from xrd_tools.analysis.xu_stitch_calibration import (
        extended_arm_digest, parse_xu_stitch_calibration_bytes,
    )
    from xrd_tools.integrate.stitch_calibration import (
        SavedCalibration, _calibration_bytes, _stage_descriptive_calibration, xu_partner_path,
    )

    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("calibration copy cancelled")
    setup = read_calibration_setup(source, project_root)
    if expected_identity is not None and tuple(expected_identity) != setup.identity:
        raise ValueError("source calibration changed; reload before saving a copy")
    if setup.partner_problem and not native_only:
        raise ValueError(f"cannot copy the xrayutilities pair: {setup.partner_problem}")
    fitted = setup.record
    if "trans_function" not in fitted:
        raise ValueError("Save As requires a fitted pyFAI goniometer calibration")
    target = setup.project_root / Path(path).expanduser()
    target = target.parent.resolve() / target.name
    if (not target.is_relative_to(setup.project_root) or target.suffix.casefold() != ".json"
            or target.stem.casefold().endswith(".xu")):
        raise ValueError("choose a new calibration JSON inside the Project")
    authored = dict(fitted.get(SETUP_KEY, {"version": 1}))
    mapping = setup.source_motors
    if source_motors is not None:
        mapping = _motor_mapping(dict(source_motors), _fitted_positions(fitted))
        validate_calibration_motor_aliases(setup, mapping)
        if tuple(mapping) != setup.source_motors:
            authored["source_motors"] = dict(mapping)
    updated_instrument = _descriptive_instrument(setup, fitted, mapping, instrument)
    if updated_instrument is not None and updated_instrument != setup.instrument:
        authored["instrument"] = updated_instrument.to_record()
    if raw_layout is not UNSET:
        authored["raw_layout"] = raw_layout.to_record() if raw_layout is not None else None
    mask = setup.mask
    if mask_path is not UNSET:
        mask = (mask_path if isinstance(mask_path, SetupMask) else
                capture_setup_mask(mask_path, setup.project_root) if mask_path else None)
        mask = _admit_mask(mask, setup.project_root, setup.detector.raw_shape if setup.detector else None)
        authored["mask"] = mask.to_record() if mask is not None else None
    if mask is not None and mask.problem:
        raise ValueError(mask.problem)
    copied = {**fitted, SETUP_KEY: authored}
    parse_authored_setup(copied, project_root=setup.project_root)
    primary_raw = _calibration_bytes(copied)
    copied_from = {
        "name": setup.path.name, "sha256": setup.primary_sha256,
        "source_motors": dict(mapping), "setup": authored,
    }
    provenance = {**setup.provenance, "descriptive_copy": copied_from}
    partner_path = xu_partner_path(target)
    xu = setup.partner_record if setup.partner_path is not None and not native_only else None
    documents = {}
    if xu is not None:
        if mapping != setup.source_motors:
            aliases = _binding_role_aliases(fitted, setup.source_motors, mapping)
            xu["acquisition"]["source_motors"] = aliases
            correction = xu["corrections"]
            if "solid_angle_arm" in correction:
                arm = correction["solid_angle_arm"]
                arm["source_motors"] = {f"{role}_angle": name for role, name in aliases.items()}
                correction["solid_angle_sha256"] = extended_arm_digest(arm)
        xu_raw = _calibration_bytes(xu)
        parse_xu_stitch_calibration_bytes(xu_raw)
        xu_provenance = {
            **setup.partner_provenance, "descriptive_copy": copied_from,
            "source_motors": xu["acquisition"]["source_motors"],
            "pyfai_calibration": {"file": target.name, "sha256": sha256(primary_raw).hexdigest()},
            "xu_calibration": {"file": partner_path.name, "sha256": sha256(xu_raw).hexdigest()},
        }
        if updated_instrument is not None:
            xu_provenance["instrument_geometry"] = updated_instrument.to_record()
        documents.update({_sidecar(partner_path): _calibration_bytes(xu_provenance), partner_path: xu_raw})
    documents.update({_sidecar(target): _calibration_bytes(provenance), target: primary_raw})
    no_partner = "" if xu is not None else setup.partner_problem or "Native calibration only"
    _stage_descriptive_calibration(setup, target, documents, mapping, mask=mask, cancelled=cancelled)
    return SavedCalibration(str(target), str(partner_path) if xu is not None else None, no_partner)
