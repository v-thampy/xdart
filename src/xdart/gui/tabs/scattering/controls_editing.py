"""Pure validation and detached-candidate edits for Controls intent."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path

from xrd_tools.analysis.angular_support import DEFAULT_RECORD_ANGULAR_SUPPORT
from xrd_tools.core.scan import SourceSpec
from xrd_tools.core.filters import compile_filter
from xrd_tools.io.mapped_drives import as_network_path
from xrd_tools.corrections.detector import DEFAULT_MIN_FLAT_FRACTION
from xrd_tools.reduction.background import FrameBackgroundPlan
from xrd_tools.session.intent_store import (
    IntentCommitAccepted,
    IntentRecaptureRequired,
    RunIntentSnapshot,
    RunIntentStore,
)
from xrd_tools.session.readiness import Tool, tool_from_mode_text
from xrd_tools.session.run_configuration import RunIntent
from xrd_tools.session.run_configuration import PoniV3OverrideIntent
from xrd_tools.session.threshold_editing import (
    ThresholdEditRefusal, ThresholdState, threshold_transition,
)
from xrd_tools.integrate.calibration import PONI_V3_SENSOR_MATERIALS
from xrd_tools.sources.selection import DirectorySourceSpec

from .contracts import SourceSelection, SourceObservation
from .controls_inventory import (
    AVERAGE_SCAN,
    BACKGROUND_DIRECTORY,
    BACKGROUND_EDIT_PATHS,
    BACKGROUND_FILE,
    BACKGROUND_FILTER,
    BACKGROUND_MATCH,
    BACKGROUND_METADATA_KEY,
    BACKGROUND_NORMALIZE,
    BACKGROUND_SCALE,
    BACKGROUND_DARK_CORRECTED,
    BACKGROUND_TYPE,
    GI_1D_AXES,
    GI_2D_AXES,
    GI_2D_COMBINED_AXIS,
    GI_2D_COMBINED_MODES,
    GI_COMPANION_MODES_2D_ARG,
    GI_ENABLED,
    GI_MOTOR,
    GI_ORIENTATION,
    GI_THETA,
    GI_TILT,
    INT_1D_AXIS,
    INT_1D_POINTS,
    INT_1D_RADIAL_AUTO,
    INT_1D_AZIM_AUTO,
    INT_2D_AXIS,
    INT_2D_RADIAL_POINTS,
    INT_2D_AZIM_POINTS,
    INT_2D_RADIAL_AUTO,
    INT_2D_AZIM_AUTO,
    INT_PATHS,
    MASK_FILE,
    MASK_SATURATION,
    OUTPUT_MODE,
    PONI_FILE,
    PROJECT_ROOT,
    RECORD_ANGULAR_SUPPORT,
    SAVE_PATH,
    SOURCE_DIRECTORY,
    SOURCE_EDIT_PATHS,
    SOURCE_FILTER,
    SOURCE_META,
    SOURCE_FORMAT_SUFFIXES,
    SOURCE_RECURSIVE,
    SOURCE_SUFFIX,
    STANDARD_1D_AXES,
    STANDARD_2D_AXES,
    THRESHOLD_ENABLED,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    integration_values,
    points_2d,
)


@dataclass(frozen=True, slots=True)
class EditRefusal:
    reason: str


@dataclass(frozen=True, slots=True)
class EditNoChange:
    pass


EditResult = RunIntent | EditRefusal | EditNoChange


ADVANCED_METHODS_1D = (
    "numpy",
    "cython",
    "BBox",
    "splitpixel",
    "lut",
    "csr",
    "nosplit_csr",
    "full_csr",
    "lut_ocl",
    "csr_ocl",
)
ADVANCED_METHODS_2D = (
    "numpy",
    "cython",
    "BBox",
    "splitpixel",
    "lut",
    "csr",
    "lut_ocl",
    "csr_ocl",
)
GI_HISTOGRAM_METHODS = ("cython", "python")
DEFAULT_GI_HISTOGRAM_METHOD = "cython"
DEFAULT_POLARIZATION_FACTOR = 0.99
#: Error models the Advanced editor offers (None = no sigma). A persisted
#: custom model is kept while it is left unchanged.
ADVANCED_ERROR_MODELS = (None, "poisson")
_ADVANCED_LEAVES = (
    "correctSolidAngle",
    "apply_polarization",
    "polarization_factor",
    "method",
    "dummy",
    "delta_dummy",
    "chi_offset",
    "safe",
    "error_model",
)
ADVANCED_FIELD_PATHS = tuple(
    (root, leaf)
    for root in ("Int1D", "Int2D")
    for leaf in _ADVANCED_LEAVES
)


@dataclass(frozen=True, slots=True)
class AdvancedDimensionValues:
    correct_solid_angle: object
    apply_polarization: object
    polarization_factor: object
    method: object
    dummy: object
    delta_dummy: object
    chi_offset: object
    safe: object
    error_model: object = None


@dataclass(frozen=True, slots=True)
class AdvancedSettingsValues:
    one_d: AdvancedDimensionValues
    two_d: AdvancedDimensionValues
    gi_enabled: object = False
    gi_method: object = DEFAULT_GI_HISTOGRAM_METHOD
    poni_v3_override_enabled: object = False
    poni_v3_material: object = "Si"
    poni_v3_thickness_m: object = 0.00045
    poni_v3_parallax: object = False
    #: Detector corrections: dark-current and flat-field image files ("" = none),
    #: and the fraction of the flat's median below which flat pixels are masked.
    dark_file: object = ""
    flat_file: object = ""
    flat_min_fraction: object = DEFAULT_MIN_FLAT_FRACTION
    record_angular_support: object = DEFAULT_RECORD_ANGULAR_SUPPORT
    #: GI-CORRECTIONS-1222 (2c): the grazing-incidence corrections group's row values (``GICorrectionValues``), None
    #: from an editor without the group; the reducer parses them into the authored spec.
    gi_corrections: object = None


def advanced_settings_values(
    snapshot: RunIntentSnapshot,
) -> AdvancedSettingsValues:
    """Project the value-only Advanced editor from one revisioned snapshot."""

    if not isinstance(snapshot, RunIntentSnapshot):
        raise TypeError("snapshot must be a RunIntentSnapshot")
    intent = snapshot.thaw()
    override = intent.poni_v3_override
    return AdvancedSettingsValues(
        one_d=_advanced_dimension_values(
            intent.bai_1d_args,
            root="Int1D",
        ),
        two_d=_advanced_dimension_values(
            intent.bai_2d_args,
            root="Int2D",
        ),
        gi_enabled=intent.gi.enabled,
        gi_method=_advanced_gi_method(intent),
        poni_v3_override_enabled=override is not None,
        poni_v3_material="Si" if override is None else override.material,
        poni_v3_thickness_m=(
            0.00045 if override is None else override.thickness_m
        ),
        poni_v3_parallax=False if override is None else override.parallax,
        dark_file=intent.dark_file,
        flat_file=intent.flat_file,
        flat_min_fraction=intent.flat_min_fraction,
        record_angular_support=intent.run_options.get("record_angular_support", DEFAULT_RECORD_ANGULAR_SUPPORT),
        gi_corrections=_gi_values(intent.gi_corrections),
    )


def _gi_values(spec):
    from xdart.gui.tools.gi_correction_values import gi_values_from_spec
    return gi_values_from_spec(spec)


def reduce_advanced_settings(
    snapshot: RunIntentSnapshot,
    values: AdvancedSettingsValues,
) -> EditResult:
    """Validate and apply one complete Advanced-dialog submission."""

    if not isinstance(snapshot, RunIntentSnapshot):
        return EditRefusal("Advanced settings lost their revision.")
    if type(values) is not AdvancedSettingsValues:
        return EditRefusal("Advanced settings are invalid.")
    current = advanced_settings_values(snapshot)
    one_d = _validate_advanced_dimension(
        values.one_d,
        current.one_d,
        root="1D",
        methods=ADVANCED_METHODS_1D,
    )
    if isinstance(one_d, EditRefusal):
        return one_d
    two_d = _validate_advanced_dimension(
        values.two_d,
        current.two_d,
        root="2D",
        methods=ADVANCED_METHODS_2D,
    )
    if isinstance(two_d, EditRefusal):
        return two_d
    if type(values.gi_enabled) is not bool:
        return EditRefusal("GI Advanced mode requires true or false.")
    if values.gi_enabled is not current.gi_enabled:
        return EditRefusal("GI mode changed outside the Advanced editor.")
    if type(values.gi_method) is not str:
        return EditRefusal("GI histogram backend is invalid.")
    if current.gi_enabled:
        if (
            values.gi_method not in GI_HISTOGRAM_METHODS
            and values.gi_method != current.gi_method
        ):
            return EditRefusal("GI histogram backend is unsupported.")
    elif values.gi_method != current.gi_method:
        return EditRefusal(
            "GI histogram backend is available only in Grazing mode."
        )
    if type(values.poni_v3_override_enabled) is not bool:
        return EditRefusal(
            "PONI v3 override enablement requires true or false."
        )
    if (
        type(values.poni_v3_material) is not str
        or values.poni_v3_material not in PONI_V3_SENSOR_MATERIALS
    ):
        return EditRefusal("PONI v3 sensor material is unsupported.")
    if type(values.poni_v3_thickness_m) is bool:
        return EditRefusal(
            "PONI v3 sensor thickness must be a finite number."
        )
    try:
        thickness = float(values.poni_v3_thickness_m)
    except (TypeError, ValueError, OverflowError):
        return EditRefusal("PONI v3 sensor thickness must be finite.")
    if not math.isfinite(thickness):
        return EditRefusal("PONI v3 sensor thickness must be finite.")
    if thickness <= 0.0:
        return EditRefusal(
            "PONI v3 sensor thickness must be greater than 0 m."
        )
    if thickness > 0.01:
        return EditRefusal(
            "PONI v3 sensor thickness must be at most 0.01 m."
        )
    if type(values.poni_v3_parallax) is not bool:
        return EditRefusal("PONI v3 parallax requires true or false.")
    if type(values.dark_file) is not str or type(values.flat_file) is not str:
        return EditRefusal("Dark and flat-field paths must be text.")
    cutoff = _finite_float(values.flat_min_fraction)
    if isinstance(cutoff, EditRefusal) or not 0.0 <= cutoff < 1.0:
        return EditRefusal("The flat cutoff must be from 0 % to below 100 % of the median.")
    recording = reduce_control_edit(snapshot, RECORD_ANGULAR_SUPPORT, values.record_angular_support)
    if isinstance(recording, EditRefusal):
        return recording
    current_gi = snapshot.thaw().gi_corrections
    desired_gi = current_gi
    if values.gi_corrections is not None:
        from xdart.gui.tools.gi_correction_values import GICorrectionValues, GIValueError, gi_spec_from_values
        if type(values.gi_corrections) is not GICorrectionValues:
            return EditRefusal("GI correction settings are invalid.")
        try:
            desired_gi = gi_spec_from_values(values.gi_corrections)
        except GIValueError as error:
            return EditRefusal(f"GI corrections: {error}")
    current = replace(current, gi_corrections=current_gi)
    desired = AdvancedSettingsValues(
        one_d=one_d,
        two_d=two_d,
        gi_enabled=values.gi_enabled,
        gi_method=values.gi_method,
        poni_v3_override_enabled=values.poni_v3_override_enabled,
        poni_v3_material=values.poni_v3_material,
        poni_v3_thickness_m=thickness,
        poni_v3_parallax=values.poni_v3_parallax,
        dark_file=values.dark_file.strip(),
        flat_file=values.flat_file.strip(),
        flat_min_fraction=cutoff,
        record_angular_support=values.record_angular_support,
        gi_corrections=desired_gi,
    )
    if desired == current:
        return EditNoChange()
    candidate = snapshot.thaw() if isinstance(recording, EditNoChange) else recording
    _install_advanced_dimension(
        candidate.bai_1d_args,
        current.one_d,
        desired.one_d,
        root="Int1D",
    )
    _install_advanced_dimension(
        candidate.bai_2d_args,
        current.two_d,
        desired.two_d,
        root="Int2D",
    )
    if (
        current.gi_enabled
        and desired.gi_method != current.gi_method
    ):
        candidate.bai_1d_args["gi_method_1d"] = desired.gi_method
        candidate.bai_2d_args["gi_method_2d"] = desired.gi_method
    candidate.poni_v3_override = (
        PoniV3OverrideIntent(
            desired.poni_v3_material,
            desired.poni_v3_thickness_m,
            desired.poni_v3_parallax,
        )
        if desired.poni_v3_override_enabled else None
    )
    candidate.dark_file = desired.dark_file
    candidate.flat_file = desired.flat_file
    candidate.flat_min_fraction = desired.flat_min_fraction
    candidate.gi_corrections = desired.gi_corrections
    return candidate


def _advanced_gi_method(intent: RunIntent) -> object:
    """Return the effective Fiber backend without rewriting legacy intent."""

    method = intent.bai_1d_args.get("gi_method_1d")
    if method is None:
        method = intent.bai_2d_args.get(
            "gi_method_2d",
            DEFAULT_GI_HISTOGRAM_METHOD,
        )
    # pyFAI's historical ``"no"`` shorthand resolves to its Python
    # histogram implementation.  Present the semantic name to the operator,
    # while leaving the stored shorthand untouched unless they choose a
    # different backend.
    return "python" if method == "no" else method


def _advanced_dimension_values(
    args: dict[object, object],
    *,
    root: str,
) -> AdvancedDimensionValues:
    polarization = args.get("polarization_factor")
    offset = (
        args.get("azimuth_offset", args.get("chi_offset", 0.0))
        if root == "Int2D"
        else args.get("chi_offset", 0.0)
    )
    return AdvancedDimensionValues(
        bool(args.get("correctSolidAngle", True)),
        polarization is not None,
        (
            DEFAULT_POLARIZATION_FACTOR
            if polarization is None
            else polarization
        ),
        args.get("method", "csr"),
        args.get("dummy"),
        args.get("delta_dummy"),
        offset,
        bool(args.get("safe", True)),
        args.get("error_model"),
    )


def _validate_advanced_dimension(
    values: object,
    current: AdvancedDimensionValues,
    *,
    root: str,
    methods: tuple[str, ...],
) -> AdvancedDimensionValues | EditRefusal:
    if type(values) is not AdvancedDimensionValues:
        return EditRefusal(f"{root} advanced settings are invalid.")
    for label, value in (
        ("solid-angle correction", values.correct_solid_angle),
        ("polarization correction", values.apply_polarization),
        ("safe integration", values.safe),
    ):
        if type(value) is not bool:
            return EditRefusal(f"{root} {label} requires true or false.")
    method = values.method
    if (
        type(method) is not str
        or (method not in methods and method != current.method)
    ):
        return EditRefusal(f"{root} integration method is unsupported.")
    factor = _finite_float(values.polarization_factor)
    if isinstance(factor, EditRefusal):
        return EditRefusal(f"{root} polarization factor must be finite.")
    if not -1.0 <= factor <= 1.0:
        return EditRefusal(
            f"{root} polarization factor must be from -1 through 1."
        )
    dummy = _optional_finite_float(values.dummy)
    if isinstance(dummy, EditRefusal):
        return EditRefusal(f"{root} dummy value must be finite or blank.")
    delta_dummy = _optional_finite_float(values.delta_dummy)
    if isinstance(delta_dummy, EditRefusal):
        return EditRefusal(
            f"{root} dummy tolerance must be finite or blank."
        )
    chi_offset = _finite_float(values.chi_offset)
    if isinstance(chi_offset, EditRefusal):
        return EditRefusal(f"{root} chi offset must be finite.")
    if (values.error_model not in ADVANCED_ERROR_MODELS
            and values.error_model != current.error_model):
        return EditRefusal(f"{root} error model is unsupported.")
    return AdvancedDimensionValues(
        values.correct_solid_angle,
        values.apply_polarization,
        (
            factor
            if values.apply_polarization
            else DEFAULT_POLARIZATION_FACTOR
        ),
        method,
        dummy,
        delta_dummy,
        chi_offset,
        values.safe,
        values.error_model,
    )


def _optional_finite_float(value: object) -> float | None | EditRefusal:
    if value is None or (type(value) is str and not value.strip()):
        return None
    return _finite_float(value)


def _install_advanced_dimension(
    args: dict[object, object],
    current: AdvancedDimensionValues,
    desired: AdvancedDimensionValues,
    *,
    root: str,
) -> None:
    if desired.correct_solid_angle != current.correct_solid_angle:
        args["correctSolidAngle"] = desired.correct_solid_angle
    if (
        desired.apply_polarization != current.apply_polarization
        or (
            desired.apply_polarization
            and desired.polarization_factor != current.polarization_factor
        )
    ):
        args["polarization_factor"] = (
            desired.polarization_factor
            if desired.apply_polarization
            else None
        )
    if desired.method != current.method:
        args["method"] = desired.method
    for key, value, old in (
        ("dummy", desired.dummy, current.dummy),
        ("delta_dummy", desired.delta_dummy, current.delta_dummy),
    ):
        if value == old:
            continue
        if value is None:
            args.pop(key, None)
        else:
            args[key] = value
    if desired.chi_offset != current.chi_offset:
        if root == "Int2D":
            args.pop("azimuth_offset", None)
        args["chi_offset"] = desired.chi_offset
    if desired.safe != current.safe:
        args["safe"] = desired.safe
    if desired.error_model != current.error_model:
        if desired.error_model is None:
            args.pop("error_model", None)
        else:
            args["error_model"] = desired.error_model


def reduce_control_edit(
    snapshot: RunIntentSnapshot,
    path: tuple[str, ...],
    value: object,
    *,
    reset_auto_gi_motor: bool = False,
    observation: SourceObservation | None = None,
) -> EditResult:
    """Validate one presentation edit before changing an independent candidate."""

    if type(path) is not tuple or not all(type(part) is str for part in path):
        return EditRefusal("Unknown control.")
    if path == AVERAGE_SCAN:
        if type(value) is not bool:
            return EditRefusal("Average Scan requires true or false.")
        intent = snapshot.thaw()
        if value and (
            type(intent.source_spec) is not SourceSpec
            or intent.live_mode
            or intent.output_mode != "Overwrite"
            or intent.processing_mode == "Int 1D (XYE)"
            or tool_from_mode_text(intent.processing_mode)
            not in {Tool.INT_1D, Tool.INT_2D}
        ):
            return EditRefusal(
                "Average Scan requires a finite image source, Overwrite "
                "output, non-Live execution, and an integration mode."
            )
        current = intent.run_options.get("series_average", False)
        if type(current) is bool and current is value:
            return EditNoChange()
        intent.run_options["series_average"] = value
        return intent
    if path == RECORD_ANGULAR_SUPPORT:
        if type(value) is not bool:
            return EditRefusal("Record angular coverage requires true or false.")
        intent = snapshot.thaw()
        current = intent.run_options.get("record_angular_support", DEFAULT_RECORD_ANGULAR_SUPPORT)
        if type(current) is bool and current is value:
            return EditNoChange()
        if value is DEFAULT_RECORD_ANGULAR_SUPPORT:  # the default needs no option (unchanged fingerprints)
            intent.run_options.pop("record_angular_support", None)
        else:
            intent.run_options["record_angular_support"] = value
        return intent
    if path in BACKGROUND_EDIT_PATHS:
        return _reduce_background_edit(snapshot, path, value)
    if path in INT_PATHS:
        return _reduce_integration_edit(snapshot, path, value)
    if path in SOURCE_EDIT_PATHS:
        return _reduce_source_edit(
            snapshot,
            path,
            value,
            reset_auto_gi_motor=reset_auto_gi_motor,
        )
    intent = snapshot.thaw()
    if path in {THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_ENABLED}:
        threshold = intent.threshold
        result = threshold_transition(
            ThresholdState(threshold.apply_threshold, threshold.threshold_min,
                           threshold.threshold_max, threshold.mask_saturation),
            {THRESHOLD_MIN: "min", THRESHOLD_MAX: "max", THRESHOLD_ENABLED: "enabled"}[path],
            value, observed_threshold_max(intent, observation))
        if isinstance(result, ThresholdEditRefusal):
            return EditRefusal(result.reason)
        if result is None:
            return EditNoChange()
        threshold.apply_threshold = result.apply_threshold
        threshold.threshold_min = result.threshold_min
        threshold.threshold_max = result.threshold_max
        threshold.mask_saturation = result.mask_saturation
        return intent
    parsed = _control_value(intent, path, value)
    if isinstance(parsed, EditRefusal):
        return parsed
    current = _current_value(intent, path)
    if parsed == current:
        return EditNoChange()
    candidate = snapshot.thaw()
    _install_value(candidate, path, parsed)
    if (
        path == PROJECT_ROOT
        and str(parsed).strip()
        and save_path_follows_project(str(intent.save_path or ""), str(intent.project_root or ""))
    ):
        candidate.save_path = processed_data_folder(str(parsed))
    if path == GI_ENABLED:
        _normalize_gi_units(
            candidate,
            was_enabled=intent.gi.enabled,
        )
    return candidate


#: Every tool's default Save Path is this folder inside the Project: Int 1D/2D, Stitch and RSM (NEXT-1210 C-6).
PROCESSED_DATA_FOLDER = "xdart_processed_data"


def processed_data_folder(project_root: str) -> str:
    """The default Save Path of every tool (Int 1D/2D, Stitch, RSM): ``<Project>/xdart_processed_data``. The
    maintainer, 2026-11-12: "the save path should be the same and derived from the project folder in all cases"."""
    return str(Path(str(project_root)).expanduser() / PROCESSED_DATA_FOLDER)


def save_path_folder(save_path: str, project_root: str) -> str:
    """The folder a Save Path names, in every tool: blank is the Project's processed-data folder, a relative path is
    inside the Project; "" when neither names one (C-14: the Data Browser follows it)."""
    text = str(save_path or "").strip()
    project = str(project_root or "").strip()
    if not text:
        return processed_data_folder(project) if project else ""
    path = Path(text).expanduser()
    if not path.is_absolute():
        if not project:
            return ""
        path = Path(project).expanduser() / path
    return str(path)


def project_output_request(save_path: str, project_root: str) -> str:
    """Interpret Int's configured output request, preserving explicit filenames and the saved spelling."""
    if not save_path:
        return ""
    path = Path(save_path).expanduser()
    if not path.is_absolute() and project_root:
        path = Path(project_root).expanduser() / path
    return str(path)


def save_path_follows_project(save_path: str, project_root: str) -> bool:
    """Whether a Project change moves this Save Path, in every tool: it is blank, or it is that Project's default
    folder however it is spelled (a relative Save Path is inside the Project). A folder the user chose is kept."""
    text = str(save_path or "").strip()
    if not text:
        return True
    project = str(project_root or "").strip()
    if not project:
        return False
    default = processed_data_folder(project)
    if _same_folder(text, default):
        return True
    spelled = os.path.expanduser(text)
    return not os.path.isabs(spelled) and _same_folder(os.path.join(os.path.expanduser(project), spelled), default)


def _same_folder(left: str, right: str) -> bool:
    """One folder however it is spelled: separators, a trailing separator, and case where the platform ignores it.
    On Windows a folder dialog returns forward slashes while the default Save Path is built with backslashes, so an
    exact comparison took the old Project's default for a separately chosen folder and left it behind (beamline
    2026-10-23); and a mapped drive is its share's network path (X: is \\\\ssrlblfs1...\\hardx, 2026-10-26)."""
    def spelled(value: str) -> str:
        return os.path.normcase(os.path.normpath(as_network_path(os.path.expanduser(value))))
    return spelled(left) == spelled(right)


def _same_output_path(left: str, right: str, *, root: str = "") -> bool:
    """One output file however its folder is spelled, but only when its filename also matches."""
    def parts(value: str) -> tuple[str, str]:
        spelling = os.path.expanduser(str(value).strip())
        if root and spelling and not os.path.isabs(spelling):
            spelling = os.path.join(root, spelling)
        spelling = os.path.normpath(spelling)
        return os.path.dirname(spelling), os.path.basename(spelling)

    if not str(left).strip() or not str(right).strip():
        return False
    left_folder, left_name = parts(left)
    right_folder, right_name = parts(right)
    return _same_folder(left_folder, right_folder) and os.path.normcase(left_name) == os.path.normcase(right_name)


def _reduce_background_edit(
    snapshot: RunIntentSnapshot, path: tuple[str, ...], value: object,
) -> EditResult:
    intent = snapshot.thaw(); plan = intent.background
    try:
        if path == BACKGROUND_TYPE:
            if type(value) is not str or value not in {
                "None", "Single BG File", "Series Average", "BG Directory"}:
                return EditRefusal("Choose a supported Background mode.")
            desired = replace(plan, mode=value, locator=None,
                dataset_path=None, frame_index=None,
                match_rule=("Scan Root + Frame Number" if value == "BG Directory" else None),
                metadata_key=None, filename_filter="", scale=1.0, normalization_key=None,
                dark_corrected=False)
        elif path in {BACKGROUND_FILE, BACKGROUND_DIRECTORY}:
            if type(value) is not str or not value.strip():
                return EditRefusal("A Background path is required.")
            if path == BACKGROUND_FILE:
                if plan.mode not in {"Single BG File", "Series Average"}:
                    return EditRefusal("Choose a file-based Background mode first.")
                if Path(value).suffix.casefold() not in {
                    ".cbf", ".edf", ".img", ".mar3450", ".raw", ".tif", ".tiff"}:
                    return EditRefusal("Mounted Background supports detector-image files only.")
            elif plan.mode != "BG Directory":
                return EditRefusal("Choose BG Directory before selecting its folder.")
            desired = replace(plan, locator=str(Path(value).expanduser().absolute()))
        elif path == BACKGROUND_MATCH:
            if plan.mode != "BG Directory" or value not in {
                "Scan Root + Frame Number", "Metadata Key", "Last Saved Before Frame"}:
                return EditRefusal("Choose a supported Background match rule.")
            desired = replace(plan, match_rule=str(value),
                              metadata_key=None if value != "Metadata Key" else plan.metadata_key)
        elif path == BACKGROUND_METADATA_KEY:
            if plan.mode != "BG Directory" or plan.match_rule != "Metadata Key" \
                    or type(value) is not str or not value.strip() or len(value.encode()) > 256:
                return EditRefusal("A bounded metadata key is required for Metadata Key matching.")
            desired = replace(plan, metadata_key=value.strip())
        elif path == BACKGROUND_FILTER:
            if plan.mode != "BG Directory" or type(value) is not str:
                return EditRefusal("Background Filter is available only for BG Directory.")
            compile_filter(value); desired = replace(plan, filename_filter=value.strip())
        elif path == BACKGROUND_DARK_CORRECTED:
            if plan.mode == "None" or type(value) is not bool:
                return EditRefusal("Choose a Background, then mark whether it is dark-corrected.")
            desired = replace(plan, dark_corrected=value)
        elif path == BACKGROUND_SCALE:
            if type(value) is bool:
                return EditRefusal("Background Scale must be finite.")
            parsed = float(value)
            if not math.isfinite(parsed): return EditRefusal("Background Scale must be finite.")
            desired = replace(plan, scale=parsed)
        else:
            if type(value) is not str:
                return EditRefusal("Background normalization must be a metadata key or None.")
            normalized = value.strip()
            key = None if normalized.casefold() == "none" else normalized
            if key is not None and (not key or len(key.encode()) > 256):
                return EditRefusal("Background normalization key is invalid.")
            desired = replace(plan, normalization_key=key)
    except (TypeError, ValueError, OverflowError):
        return EditRefusal("Background value is invalid.")
    if desired == plan: return EditNoChange()
    candidate = snapshot.thaw(); candidate.background = desired
    return candidate


def observed_saturation(intent: RunIntent, observation: SourceObservation | None,
                        *, detector: str | None = None):
    """The selected input's automatic ceiling (decision 39), as its run's admission resolves it.

    The value its header records, else the calibration detector's documented counter limit, else its
    data type's maximum; a Directory takes the documented limit alone (its run shares one ceiling).
    None when unknown, or when the observation is not this exact selected input's.
    """
    from xrd_tools.core.invalid import resolve_detector_saturation

    from .detector_projection import poni_detector

    if observation is None or observation.source != intent.source_spec:
        return None
    if detector is None:
        detector = poni_detector(intent.poni_file)
    if type(intent.source_spec) is DirectorySourceSpec:
        return resolve_detector_saturation(detector=detector, dtype=None)
    return resolve_detector_saturation(recorded=observation.recorded_saturation,
                                       detector=detector, dtype=observation.raw_dtype)


def observed_threshold_max(intent: RunIntent, observation: SourceObservation | None) -> float | None:
    """The transitions' default maximum: the largest value the automatic ceiling keeps (one below it).
    Only this selected input's header and calibration provide it."""
    ceiling = observed_saturation(intent, observation)
    return None if ceiling is None else float(ceiling.value - 1)


def canonicalize_threshold_intent(intent: RunIntent) -> bool:
    """Materialize the displayed lower default for an explicit band.

    The automatic band retains the existing saturation-policy encoding for
    saved-session/headless compatibility. Its type limit is resolved once
    from native metadata, not from observed pixel values. Explicit None upper
    bounds from older headless callers remain open-ended; no PONI guessing.
    """
    threshold = intent.threshold
    changed = False
    if threshold.apply_threshold:
        if threshold.threshold_min is None:
            threshold.threshold_min = 0.0
            changed = True
    return changed


def commit_canonical_threshold_once(
    store: RunIntentStore, snapshot: RunIntentSnapshot
) -> RunIntentSnapshot | IntentRecaptureRequired:
    """Single-shot canonicalize-through-the-store.

    Returns ``snapshot`` itself when it is already canonical, the accepted
    canonical snapshot when the store accepted OUR revision, or the store's
    conflict ticket UNTOUCHED when an intervening edit landed first.  This
    function NEVER consumes another writer's revision: the post-operator
    canonicalization path must surface a COMMIT_RACE carrying the exact
    current snapshot, not silently adopt an unrelated edit into a
    replacement capture (Codex bounded rework, 2026-08-04).

    Hosted HERE rather than in the start pipeline because candidate
    mutation belongs to the editing module: callers hand in a snapshot and
    receive a snapshot (or the store's own ticket) back, so no raw thawed
    ``RunIntent`` ever crosses a kernel-module boundary (the semantic
    architecture guard permits a raw intent outside the reducer only as
    the direct candidate of a store ``commit``).
    """
    intent = snapshot.thaw()
    if not canonicalize_threshold_intent(intent):
        return snapshot
    result = store.commit(intent, expected_revision=snapshot.revision)
    if isinstance(result, IntentCommitAccepted):
        return result.snapshot
    return result


def commit_canonical_threshold(
    store: RunIntentStore, snapshot: RunIntentSnapshot
) -> RunIntentSnapshot | None:
    """Retrying canonicalize-through-the-store for the INITIAL capture path
    only, where no capture identity exists yet: the capture must describe
    whatever the store currently holds, so consuming a newer revision and
    canonicalizing THAT is exactly right there — unlike the post-operator
    path, which owns a specific accepted revision and must surface a
    conflict instead (see :func:`commit_canonical_threshold_once`).
    Exhaustion returns ``None`` and the caller must refuse with a typed
    outcome — a raw non-canonical capture is never produced.
    """
    for _ in range(3):
        outcome = commit_canonical_threshold_once(store, snapshot)
        if isinstance(outcome, RunIntentSnapshot):
            return outcome
        snapshot = outcome.snapshot
    return None


def _normalize_gi_units(intent: RunIntent, *, was_enabled: bool) -> None:
    current_1d = str(intent.bai_1d_args.get("unit") or "q_A^-1")
    current_2d = str(intent.bai_2d_args.get("unit") or "q_A^-1")
    prior_1d = _axis_semantic(was_enabled, intent.gi.mode_1d, current_1d)
    prior_2d = _axis_semantic(was_enabled, intent.gi.mode_2d, current_2d)
    if intent.gi.enabled:
        unit_1d = (
            "qip_A^-1"
            if intent.gi.mode_1d == "q_ip"
            else "qoop_A^-1"
            if intent.gi.mode_1d == "q_oop"
            else "q_A^-1"
        )
        unit_2d = (
            "qip_A^-1"
            if intent.gi.mode_2d == "qip_qoop"
            else "q_A^-1"
        )
    else:
        unit_1d = (
            current_1d
            if current_1d in STANDARD_1D_AXES.values()
            else "q_A^-1"
        )
        unit_2d = (
            current_2d
            if current_2d in STANDARD_2D_AXES.values()
            else "q_A^-1"
        )
    next_1d = _axis_semantic(intent.gi.enabled, intent.gi.mode_1d, unit_1d)
    next_2d = _axis_semantic(intent.gi.enabled, intent.gi.mode_2d, unit_2d)
    _normalize_unit(
        intent.bai_1d_args,
        unit_1d,
        clear_range=prior_1d != next_1d,
    )
    _normalize_unit(
        intent.bai_2d_args,
        unit_2d,
        clear_range=prior_2d != next_2d,
    )


def _axis_semantic(enabled: bool, mode: str, unit: str) -> str:
    if not enabled:
        return unit
    return {
        "q_total": "q_A^-1",
        "q_chi": "q_A^-1",
        "q_ip": "qip_A^-1",
        "qip_qoop": "qip_A^-1",
        "q_oop": "qoop_A^-1",
    }.get(mode, f"gi:{mode}")


def _normalize_unit(
    values: dict[object, object], unit: str, *, clear_range: bool
) -> None:
    values["unit"] = unit
    if clear_range:
        values.pop("radial_range", None)


def _reduce_integration_edit(
    snapshot: RunIntentSnapshot,
    path: tuple[str, ...],
    value: object,
) -> EditResult:
    intent = snapshot.thaw()
    current_values = integration_values(intent)
    current = current_values[path]
    candidate = snapshot.thaw()

    if path in {
        INT_1D_POINTS,
        INT_2D_RADIAL_POINTS,
        INT_2D_AZIM_POINTS,
    }:
        parsed = _integer(value)
        if isinstance(parsed, EditRefusal) or parsed <= 0:
            return EditRefusal("Integration points must be a positive integer.")
        # A loaded GI intent may carry an intentional asymmetric ``npt_oop``
        # for the future Advanced editor.  Re-entering the visible main value
        # is still an edit when that hidden dimension differs: the compact
        # one-Pts surface owns the symmetric setting.
        gi_1d_grid_already_symmetric = (
            path != INT_1D_POINTS
            or not intent.gi.enabled
            or intent.bai_1d_args.get("npt_oop", parsed) == parsed
        )
        if parsed == current and gi_1d_grid_already_symmetric:
            return EditNoChange()
        if path == INT_1D_POINTS:
            _install_alias(
                candidate.bai_1d_args,
                ("npt", "numpoints", "npt_rad"),
                "npt",
                parsed,
            )
            # The compact GI surface deliberately exposes one point count, as
            # production does.  A main-form edit therefore re-synchronizes the
            # two FiberIntegrator dimensions.  An asymmetric ``npt_oop`` loaded
            # from an existing intent remains untouched until the user edits
            # this field, preserving the value for a future fully-owned
            # Advanced override instead of exposing a half-wired second box.
            if intent.gi.enabled:
                candidate.bai_1d_args["npt_oop"] = parsed
        else:
            radial, azimuthal = points_2d(candidate.bai_2d_args)
            if path == INT_2D_RADIAL_POINTS:
                radial = parsed
            else:
                azimuthal = parsed
            candidate.bai_2d_args.pop("npt", None)
            candidate.bai_2d_args["npt_rad"] = radial
            candidate.bai_2d_args["npt_azim"] = azimuthal
        return candidate

    if path in {INT_1D_AXIS, INT_2D_AXIS}:
        if type(value) is not str:
            return EditRefusal("Choose a supported integration axis.")
        axes = (
            GI_1D_AXES
            if intent.gi.enabled and path == INT_1D_AXIS
            else GI_2D_AXES
            if intent.gi.enabled
            else STANDARD_1D_AXES
            if path == INT_1D_AXIS
            else STANDARD_2D_AXES
        )
        companions: tuple[str, ...] = ()
        if intent.gi.enabled and path == INT_2D_AXIS and value == GI_2D_COMBINED_AXIS:
            # Two existing modes selected together: qip_qoop stays the primary.
            selected, companions = GI_2D_COMBINED_MODES
        else:
            selected = axes.get(value)
        if selected is None:
            return EditRefusal("Choose a supported integration axis.")
        if value == current:
            return EditNoChange()
        if intent.gi.enabled:
            if path == INT_1D_AXIS:
                candidate.gi.mode_1d = selected
                candidate.bai_1d_args["unit"] = (
                    "qip_A^-1"
                    if selected == "q_ip"
                    else "qoop_A^-1"
                    if selected == "q_oop"
                    else "q_A^-1"
                )
                candidate.bai_1d_args.pop("radial_range", None)
            else:
                candidate.gi.mode_2d = selected
                candidate.bai_2d_args["unit"] = (
                    "qip_A^-1"
                    if selected == "qip_qoop"
                    else "q_A^-1"
                )
                candidate.bai_2d_args.pop("radial_range", None)
                candidate.bai_2d_args.pop(GI_COMPANION_MODES_2D_ARG, None)
                if companions:
                    candidate.bai_2d_args[GI_COMPANION_MODES_2D_ARG] = list(companions)
        elif path == INT_1D_AXIS:
            candidate.bai_1d_args["unit"] = selected
            candidate.bai_1d_args.pop("radial_range", None)
        else:
            candidate.bai_2d_args["unit"] = selected
            candidate.bai_2d_args.pop("radial_range", None)
        return candidate

    if path in {
        INT_1D_RADIAL_AUTO,
        INT_1D_AZIM_AUTO,
        INT_2D_RADIAL_AUTO,
        INT_2D_AZIM_AUTO,
    }:
        if type(value) is not bool:
            return EditRefusal("An Auto control requires true or false.")
        if value is current:
            return EditNoChange()
        args, key = _range_owner(candidate, path)
        if value:
            args.pop(key, None)
        else:
            root, name = path
            dimension = name.removesuffix("_auto")
            args[key] = (
                float(current_values[(root, f"{dimension}_low")]),
                float(current_values[(root, f"{dimension}_high")]),
            )
        return candidate

    parsed = _finite_float(value)
    if isinstance(parsed, EditRefusal):
        return parsed
    if parsed == current:
        return EditNoChange()
    root, leaf = path
    dimension, edge = leaf.rsplit("_", 1)
    other_edge = "high" if edge == "low" else "low"
    other = float(current_values[(root, f"{dimension}_{other_edge}")])
    low, high = (parsed, other) if edge == "low" else (other, parsed)
    if low > high:
        return EditRefusal("Integration range minimum cannot exceed maximum.")
    args, key = _range_owner(candidate, path)
    args[key] = (low, high)
    return candidate


def _range_owner(
    intent: RunIntent,
    path: tuple[str, ...],
) -> tuple[dict[object, object], str]:
    root, leaf = path
    args = intent.bai_1d_args if root == "Int1D" else intent.bai_2d_args
    key = "radial_range" if leaf.startswith("radial_") else "azimuth_range"
    return args, key


def _install_alias(
    values: dict[object, object],
    aliases: tuple[str, ...],
    default: str,
    value: object,
) -> None:
    owner = next((alias for alias in aliases if alias in values), default)
    for alias in aliases:
        if alias != owner:
            values.pop(alias, None)
    values[owner] = value


def _reduce_source_edit(
    snapshot: RunIntentSnapshot,
    path: tuple[str, ...],
    value: object,
    *,
    reset_auto_gi_motor: bool = False,
) -> EditResult:
    candidate = snapshot.thaw()
    source = candidate.source_spec
    if path == SOURCE_META:
        metadata_format = _metadata_format_value(value)
        if isinstance(metadata_format, EditRefusal):
            return metadata_format
        if type(source) is DirectorySourceSpec:
            if metadata_format == source.metadata_format:
                return EditNoChange()
            candidate.source_spec = DirectorySourceSpec(
                root=source.root,
                recursive=source.recursive,
                suffixes=source.suffixes,
                name_filter=source.name_filter,
                generation=source.generation + 1,
                metadata_format=metadata_format,
            )
            return _finish_source_edit(
                candidate,
                reset_auto_gi_motor=reset_auto_gi_motor,
            )
        if type(source) is SourceSpec:
            options = dict(source.options)
            current = options.get("metadata_format", "auto")
            if "metadata_format" in options and metadata_format == current:
                return EditNoChange()
            options["metadata_format"] = metadata_format
            candidate.source_spec = SourceSpec(
                uri=source.uri,
                kind=source.kind,
                metadata_uri=source.metadata_uri,
                entry=source.entry,
                options=options,
            )
            return _finish_source_edit(
                candidate,
                reset_auto_gi_motor=reset_auto_gi_motor,
            )
        return EditRefusal("Choose an image source before editing Meta Type.")
    if type(source) is not DirectorySourceSpec:
        return EditRefusal(
            "Choose an Image Directory source before editing directory options."
        )
    root = source.root
    recursive = source.recursive
    suffixes = source.suffixes
    name_filter = source.name_filter
    if path == SOURCE_DIRECTORY:
        if type(value) is not str or not value.strip():
            return EditRefusal("A source directory path is required.")
        root = Path(value).expanduser()
    elif path == SOURCE_RECURSIVE:
        if type(value) is not bool:
            return EditRefusal("Subdirs requires true or false.")
        recursive = value
    elif path == SOURCE_SUFFIX:
        if source.suffixes not in SOURCE_FORMAT_SUFFIXES.values():
            return EditRefusal(
                "Use Choose source to replace this exact complete source."
            )
        if type(value) is not str or value not in SOURCE_FORMAT_SUFFIXES:
            return EditRefusal("Choose a file type.")
        suffixes = SOURCE_FORMAT_SUFFIXES[value]
    else:
        if type(value) is not str:
            return EditRefusal("A source filter must be text.")
        name_filter = value.strip() or None
    desired = (root, recursive, suffixes, name_filter)
    current = (
        source.root,
        source.recursive,
        source.suffixes,
        source.name_filter,
    )
    if desired == current:
        return EditNoChange()
    candidate.source_spec = DirectorySourceSpec(
        root=root,
        recursive=recursive,
        suffixes=suffixes,
        name_filter=name_filter,
        generation=source.generation + 1,
        metadata_format=source.metadata_format,
    )
    return _finish_source_edit(
        candidate,
        reset_auto_gi_motor=reset_auto_gi_motor,
    )


def _finish_source_edit(
    candidate: RunIntent,
    *,
    reset_auto_gi_motor: bool,
) -> RunIntent:
    """Keep a page-owned automatic motor pick scoped to its source.

    The page supplies ``reset_auto_gi_motor`` only when its provenance marker
    proves that the current motor was selected automatically for the source
    being replaced.  Explicit user selections therefore remain sticky, while
    an automatic pick is reset in the SAME source-edit candidate and cannot
    leak into a new source revision.
    """

    if reset_auto_gi_motor:
        candidate.gi.incidence_motor = "Manual"
    return candidate


def _metadata_format_value(value: object) -> str | None | EditRefusal:
    if type(value) is not str:
        return EditRefusal("Choose a metadata type.")
    normalized = value.strip().lower()
    if normalized == "none":
        return None
    if normalized in {"auto", "txt", "pdi", "metadata", "spec"}:
        return normalized
    return EditRefusal("Choose a metadata type.")


def reduce_source_selection(
    snapshot: RunIntentSnapshot,
    source: SourceSelection,
    *,
    reset_auto_gi_motor: bool = False,
) -> EditResult:
    """Replace the complete selected source in one candidate value."""

    if type(source) not in {SourceSpec, DirectorySourceSpec}:
        return EditRefusal("Choose a complete supported source.")
    candidate = snapshot.thaw()
    if candidate.source_spec == source:
        return EditNoChange()
    candidate.source_spec = source
    return _finish_source_edit(
        candidate,
        reset_auto_gi_motor=reset_auto_gi_motor,
    )


def _control_value(
    intent: RunIntent,
    path: tuple[str, ...],
    value: object,
) -> object | EditRefusal:
    if path in {PROJECT_ROOT, SAVE_PATH, PONI_FILE, MASK_FILE}:
        if (path == MASK_FILE and type(value) is str and value
                and Path(value).suffix.lower() not in {".edf", ".npy"}):
            return EditRefusal("Mask files must use .edf or .npy")
        if path == SAVE_PATH and type(value) is str and (dotted := _dotted_folder(intent, value)):
            return EditRefusal(
                f"A Save Path folder name may not contain a dot ({dotted}): a name with a dot reads "
                "as an output file name. Rename the folder or choose another one.")
        return value if type(value) is str else EditRefusal("A path must be text.")
    if path == OUTPUT_MODE:
        return (
            value
            if value in {"Overwrite", "Append"}
            else EditRefusal("Output mode must be Overwrite or Append.")
        )
    if path in {GI_ENABLED, MASK_SATURATION}:
        return (
            value
            if type(value) is bool
            else EditRefusal("A boolean control requires true or false.")
        )
    if path == GI_MOTOR:
        if type(value) is not str or not value:
            return EditRefusal("Unknown incidence-motor selection.")
        return value
    if path in {GI_THETA, GI_TILT}:
        return _finite_float(value)
    if path == GI_ORIENTATION:
        parsed = _integer(value)
        if isinstance(parsed, EditRefusal) or not 1 <= parsed <= 8:
            return EditRefusal(
                "Sample orientation must be an integer from 1 through 8."
            )
        return parsed
    return EditRefusal("Unknown control.")


def _dotted_folder(intent: RunIntent, value: str) -> str:
    """The name of the existing folder *value* names when that name has a dot, which a Save Path refuses
    (maintainer, 2026-10-26: "the save path can simply reject a folder name with a dot with a message saying why"; a
    notebook replay reads such a name as an output file name), else "". A dotted name that is no folder names an
    output file and stays allowed; a relative one is the Project's, as the Save Path is, and ``.`` or ``..`` name the
    folder they lead to (Codex N-2f830f81 DOT-R1: ``.processed`` has a dot but no suffix). An empty one names no
    folder (Codex N-c180484e: clearing the field under a dotted Project stays allowed)."""
    if not value.strip():
        return ""
    folder = Path(value).expanduser()
    if not folder.is_absolute() and str(intent.project_root or "").strip():
        folder = Path(str(intent.project_root)).expanduser() / folder
    name = Path(os.path.normpath(folder)).name
    if "." not in name:
        return ""
    try:
        return name if Path(os.path.normpath(folder)).is_dir() else ""
    except OSError:
        return ""


def _finite_float(value: object) -> float | EditRefusal:
    if type(value) is bool:
        return EditRefusal("A finite numeric value is required.")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return EditRefusal("A finite numeric value is required.")
    return (
        parsed
        if math.isfinite(parsed)
        else EditRefusal("A finite numeric value is required.")
    )


def _integer(value: object) -> int | EditRefusal:
    if type(value) is int:
        return value
    if type(value) is str and value.strip().lstrip("+-").isdigit():
        return int(value)
    return EditRefusal("An integer value is required.")


def _current_value(intent: RunIntent, path: tuple[str, ...]) -> object:
    values = {
        PROJECT_ROOT: intent.project_root,
        SAVE_PATH: intent.save_path,
        OUTPUT_MODE: intent.output_mode,
        PONI_FILE: intent.poni_file,
        MASK_FILE: intent.mask_file,
        GI_ENABLED: intent.gi.enabled,
        GI_MOTOR: intent.gi.incidence_motor,
        GI_THETA: intent.gi.th_val,
        GI_ORIENTATION: intent.gi.sample_orientation,
        GI_TILT: intent.gi.tilt_angle,
        MASK_SATURATION: intent.threshold.mask_saturation,
    }
    return values[path]


def _install_value(
    intent: RunIntent,
    path: tuple[str, ...],
    value: object,
) -> None:
    if path == PROJECT_ROOT:
        intent.project_root = value  # type: ignore[assignment]
    elif path == SAVE_PATH:
        intent.save_path = value  # type: ignore[assignment]
    elif path == OUTPUT_MODE:
        intent.output_mode = value  # type: ignore[assignment]
    elif path == PONI_FILE:
        intent.poni_file = value  # type: ignore[assignment]
    elif path == MASK_FILE:
        intent.mask_file = value  # type: ignore[assignment]
    elif path == GI_ENABLED:
        intent.gi.enabled = value  # type: ignore[assignment]
    elif path == GI_MOTOR:
        intent.gi.incidence_motor = value  # type: ignore[assignment]
    elif path == GI_THETA:
        intent.gi.th_val = value  # type: ignore[assignment]
    elif path == GI_ORIENTATION:
        intent.gi.sample_orientation = value  # type: ignore[assignment]
    elif path == GI_TILT:
        intent.gi.tilt_angle = value  # type: ignore[assignment]
    else:
        intent.threshold.mask_saturation = value  # type: ignore[assignment]
