"""Native Stitch selections projected onto existing finite operation owners."""
import json
from dataclasses import dataclass, replace
from pathlib import Path

from xrd_tools.analysis.module_transaction import (
    MetadataColumnSelector, ModuleKind, ModuleOutputRequest, ModuleSourceReceipt,
    ModuleSourceGroupReceipt,
)
from xrd_tools.analysis.scan_operations import (
    AnalysisDisposition, MetadataTablePlan,
    run_metadata_table,
)
from xrd_tools.analysis.stitch_operation import (
    StitchGeometryInput, StitchGeometryKind, StitchOperationPlan, XuStitchOperationPlan,
    capture_stitch_geometry, prepare_stitch_operation, stitch_output_current,
)
from xrd_tools.analysis.stitch_sources import planned_group_label, resolve_stitch_sources
from xrd_tools.analysis.xu_stitch_calibration import (
    XuStitchCalibrationInput, capture_xu_stitch_calibration,
)
from xrd_tools.core.geometry.xu_runtime import XuRuntimeUnsupported, xu_runtime_session
from xrd_tools.integrate.frame_screen import FrameScreenPolicy
from xrd_tools.integrate.xu_stitch import XuStitchScienceRefused, resolve_xu_stitch_effective_geometry
from xrd_tools.io.analysis_artifact import (
    AnalysisArtifactKind, AnalysisArtifactOverwrite, analysis_output_refusal,
)
from xrd_tools.io.output_path import (
    generated_artifact_family, is_artifact_family, resolve_finite_output_target, scan_family,
)


def _combined(group):
    # Multiple entries of one NeXus file remain one source/file output.
    return len({(str(Path(spec.uri).resolve()), spec.options.get("scan"))
                for spec in group}) > 1


def _automatic_family(form, members):
    return generated_artifact_family(scan_family(members), grazing_incidence=form.gi is not None)


def _families(form, resolution, project):
    """Readable slots are independent of frame subsets and processing settings."""
    from .stitch_values import StitchToolPreflightRefused
    groups = resolution.groups

    def refused(code, message):
        if resolution.skipped:
            skipped = "; ".join(f"{Path(path).relative_to(project)} · scan {scan}: {reason}"
                                for path, scan, reason in resolution.skipped)
            message += f". Skipped scans: {skipped}"
        return StitchToolPreflightRefused(code, message)

    explicit = list(form.output_families or ("",) * len(groups))
    if len(explicit) != len(groups):
        raise refused("OUTPUT_FAMILY_COUNT_MISMATCH",
            "Enter one result name per output, separated by ; (blank names are automatic)")
    if form.output_family:
        combined = [i for i, group in enumerate(groups) if _combined(group)]
        if len(groups) == 1:
            explicit[0] = form.output_family
        elif len(combined) == 1:
            explicit[combined[0]] = form.output_family
        else:
            raise refused("OUTPUT_FAMILY_COUNT_MISMATCH",
                "For multiple outputs, enter result names in output order separated by ;")
    families, seen = [], set()
    for index, (group, name, members) in enumerate(zip(groups, explicit, resolution.names), 1):
        if not name:  # as Int names a result: the scan's name, _gi for grazing incidence
            name = _automatic_family(form, members)
            if _combined(group) and not is_artifact_family(name):
                raise refused("OUTPUT_FAMILY_REQUIRED",
                    f"Output {index} combines sources and its automatic name {name!r} is not a "
                    "result name of at most 80 characters; enter one under Advanced · Result names")
        if not is_artifact_family(name):
            raise refused("OUTPUT_FAMILY_INVALID",
                f"Output {index} name {name!r} is invalid; choose a readable name of at most 80 characters")
        if name.casefold() in seen:
            raise refused("OUTPUT_FAMILY_COLLISION",
                f"Multiple outputs use {name!r}; choose distinct result names")
        seen.add(name.casefold())
        families.append(name)
    return tuple(families), tuple(not name for name in explicit)


def _recorded_gi(gi, tables):
    """The form's grazing incidence as one output's scans record it: a sample circle (mu, phi) none of them
    records reads 0 (bound to None, and returned so Preview says so); one only some of them record is refused,
    naming a scan without it (Codex review F3). Each output decides from its own scans, as outputs are
    independent results (the maintainer, 2026-12-01, C2: "Per output")."""
    sources = ((spec.uri, spec.options.get("scan", "-"), {column.name for column in table.columns})
               for spec, table in tables)
    return resolve_stitch_gi(gi, sources)


def resolve_stitch_gi(gi, source_columns):
    """Resolve recorded sample circles from exact member metadata columns."""
    from .stitch_values import StitchToolPreflightRefused

    if gi is None:
        return None, ()
    names = tuple(source_columns)
    pairs, unrecorded = [], []
    for role, motor in gi.sample_motors:
        lacking = [(path, scan) for path, scan, recorded in names
                   if motor is not None and motor not in recorded]
        if motor is not None and len(lacking) == len(names):
            motor = None
            unrecorded.append(role)
        elif lacking:
            path, scan = lacking[0]
            raise StitchToolPreflightRefused("GI_SAMPLE_CIRCLE_MIXED",
                f"{role} ({motor}) is recorded by some selected scans and not others, not by {path} "
                f"(scan {scan}): select scans that record the same sample circles")
        pairs.append((role, motor))
    read = {gi.incidence_motor, gi.tilt_motor, *(motor for _role, motor in pairs)}
    return replace(
        gi, sample_motors=tuple(pairs),
        motor_zeros=tuple((motor, zero) for motor, zero in gi.motor_zeros if motor in read),
        reversed_motors=tuple(motor for motor in gi.reversed_motors if motor in read),
    ), tuple(unrecorded)


def _check_output_directory(target, project):
    """Qualify existing ancestry without creating directories during Preview."""
    from .stitch_values import StitchToolPreflightRefused, _inside_project
    _inside_project(target, project, "output")
    ancestor = Path(target).parent
    while not ancestor.exists() and not ancestor.is_symlink():
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise StitchToolPreflightRefused("OUTPUT_PARENT_UNAVAILABLE",
            f"Output ancestor is not a directory: {ancestor}")


def create_native_output_directory(request):
    """Run-only setup; the existing publisher still owns target admission."""
    target = Path(request.module.output.target)
    project = Path(request.manifest.project_root)
    _check_output_directory(target, project)
    target.parent.mkdir(parents=True, exist_ok=True)
    _check_output_directory(target, project)


def _affine_geometry_warning(request):
    """Display-only caution from captured geometry and selected motor facts."""
    if type(request.plan) is not StitchOperationPlan:
        return None
    geometry = request.plan.geometry
    if geometry.request.kind is not StitchGeometryKind.PYFAI_GONIOMETER_JSON:
        return None
    asset = json.loads(geometry.content)
    constants = asset["trans_function"].get("constants", {})
    from xrd_tools.core.geometry.stacked_arm import STACKED_ARM_MARKERS
    markers = [constants.get(name) for name in STACKED_ARM_MARKERS] if type(constants) is dict else []
    if any(type(marker) in (int, float) and marker == 1 for marker in markers):
        return None
    bindings = dict(geometry.request.source_motors)
    nu = bindings.get("nu_angle", bindings.get("nu"))
    delta = bindings.get("del_angle", bindings.get("del"))
    if not nu or not delta:
        return None
    from xrd_tools.core.geometry import Diffractometer
    try:
        instrument = Diffractometer.from_pyfai_goniometer(asset, source_motors=bindings)
    except (KeyError, ValueError, TypeError, NotImplementedError, SyntaxError):
        # Preview's warning does not change existing model admission semantics.
        return None
    if (getattr(instrument, "stacked_arm", None) is not None
        or not instrument.rot1.is_active or instrument.rot1.source_motor != nu
        or not instrument.rot2.is_active or instrument.rot2.source_motor != delta
        or instrument.rot3.is_active):
        return None
    for contribution in request.manifest.contributions:
        values = {(name, occurrence): value for name, occurrence, value in contribution.values}
        if values[(nu, 0)] != 0 and values[(delta, 0)] != 0:
            return (
                f"{Path(request.module.output.target).name}: this calibration uses independent Euler "
                "mappings, and selected frames have both del and nu nonzero. If del is mounted on nu, "
                "these mappings do not describe that rotation order; create a stacked calibration "
                "before using these results."
            )
    return None


def _records_transmission(spec, table, foil) -> bool:
    """Whether a scan records its transmission under a foil choice naming the column (NORMALIZATION-TRANSM-1229),
    from its own physical columns as its table's read found them; False without such a choice."""
    from xrd_tools.analysis.scan_operations import metadata_table_physical_names
    from xrd_tools.corrections.normalization import BeamNormalizationRefused, records_transmission
    from .stitch_values import StitchToolPreflightRefused
    if foil is None or foil.transmission_selector is None:
        return False
    try:
        return records_transmission(metadata_table_physical_names(table), foil.transmission_selector.name)
    except BeamNormalizationRefused as error:
        raise StitchToolPreflightRefused(error.code,
            f"{spec.uri} (entry {spec.entry or '-'}, scan {spec.options.get('scan', '-')}): {error}") from None


def capture_native_stitch_plan(form, project, gi):
    """Bind the native calibration, correction assets and scientific settings."""
    from .stitch_values import StitchToolPreflightRefused, read_stitch_form_calibration

    setup = read_stitch_form_calibration(form) if form.expected_calibration_assets else None
    common = dict(npt_1d=form.npt_1d, unit=form.unit, radial_range=form.q_range,
                  monitor_selector=form.monitor_selector, max_frame_bytes=form.max_frame_bytes,
                  native_records=True, conditioning=form.conditioning, mask_path=form.mask_path,
                  expected_mask_sha256=form.expected_mask_sha256,
                  frame_screen=FrameScreenPolicy(exclude=form.frame_screen), gi=gi,
                  azimuth_range_1d=form.chi_range_1d)
    if form.foil_normalization is not None:  # the plan's default (None) otherwise: its identity unchanged
        common.update(foil_normalization=form.foil_normalization)
    if form.bad_pixels.active:  # HOT-PIXEL-MASK-1229; off keeps the plan's identity
        common.update(hot_pixel_cutoff=form.hot_pixel_cutoff, dead_pixels=form.dead_pixels,
                      unchanged_frames=form.unchanged_frames)
    if form.mode == "2d":  # the map on its own axis as Int 2D's, and I(q) beside it on the 1-D one
        common.update(mode="2d", npt_rad_2d=form.npt_rad_2d, npt_azim_2d=form.npt_azim_2d,
                      azimuth_range=form.chi_range, map_unit=form.map_unit,
                      map_radial_range=form.map_radial_range)
    if form.backend == "multigeometry":
        geometry = capture_stitch_geometry(StitchGeometryInput(
            form.geometry_path, form.geometry_kind,
            expected_sha256=setup.primary_sha256 if setup else form.expected_geometry_sha256,
            source_motors=form.source_motors,
            reference_motor_positions=form.poni_references, image_rotation=form.image_rotation,
            image_flip=form.image_flip,
        ))
        plan = StitchOperationPlan(
            geometry, use_detector_mask=form.use_detector_mask,
            sample_position=form.sample_position, correct_solid_angle=form.correct_solid_angle,
            polarization_factor=form.polarization_factor, error_model=form.error_model,
            dark_path=form.dark_path, flat_path=form.flat_path,
            flat_min_fraction=form.flat_min_fraction, **common)
        motors = tuple(source for _name, source in form.source_motors)
        energy_name = "energy"
    else:
        from xrd_tools.integrate.stitch_calibration import xu_calibration_path
        calibration = capture_xu_stitch_calibration(  # a pyFAI file's partner, saved beside it
            XuStitchCalibrationInput(xu_calibration_path(form.geometry_path, project)), project_root=project)
        if setup is not None and calibration.raw_sha256 != (setup.partner_sha256 or setup.primary_sha256):
            raise StitchToolPreflightRefused("CALIBRATION_BINDING_CHANGED", "XU calibration asset changed")
        runtime_owner = xu_runtime_session()
        with runtime_owner as session:
            effective = resolve_xu_stitch_effective_geometry(calibration, session).projection
        if runtime_owner.execution_record is None:
            raise StitchToolPreflightRefused("XU_RUNTIME_CONFIG_RESTORE_FAILED")
        plan = XuStitchOperationPlan(calibration, effective, polarization_factor=form.polarization_factor,
                                     dark_path=form.dark_path, flat_path=form.flat_path,
                                     flat_min_fraction=form.flat_min_fraction,
                                     allow_extrapolation=form.allow_extrapolation, **common)
        acquisition = calibration.projection.value["acquisition"]
        motors = tuple(name for name in acquisition["source_motors"].values()
                       if name is not None)  # a single 2θ arm reads no nu
        energy_name = acquisition["source_energy_selector"]
    if gi is not None:  # every frame's sample circles: the incidence, the tilt, mu and phi
        motors += gi.metadata_names()
    return plan, motors, energy_name


@dataclass(frozen=True, slots=True)
class StitchPlannedOutput:
    """One output of a Stitch Run, planned before any is prepared (SKIP-REFUSED-SCANS-1224): its place among the
    Run's outputs, its exact planned group (prepared at its turn through ``planned_group``, the seam Live uses) and
    its family, bound to the group first so an output refused at its turn never shifts the names after it."""
    index: int
    total: int
    group: object
    family: str
    automatic_family: bool
    #: why the source search could not lower this output whole ("" when it did); it is checked again at its turn,
    #: or, with no family it could be given, refused there by ``label``, its scans (SKIP-REFUSED-SCANS-1224)
    refusal: str = ""
    label: str = ""


@dataclass(frozen=True, slots=True)
class StitchOutputPlan:
    """A Stitch Run's outputs in order, and the scans its source search skipped (each (path, scan, reason))."""
    outputs: tuple = ()
    skipped: tuple = ()


def _check_native_paths(form, project, *, planned_output=None):
    """Qualify the shared output folder and the source paths for this check."""
    from .stitch_values import StitchSharedSetupRefused, _inside_project

    target, paths = form.output_path, form.source_selection.paths
    if planned_output is not None:
        folder = Path(target).parent
        try:
            folder.resolve().relative_to(project)
        except (OSError, ValueError) as error:
            raise StitchSharedSetupRefused("OUTPUT_OUTSIDE_PROJECT",
                                           "output must resolve inside the selected Project") from error
        target = resolve_finite_output_target(folder, planned_output.family, operation_token=f"stitch-{form.mode}")
        paths = planned_output.group.paths
    _check_output_directory(target, project)
    for path in paths:
        # The Project root itself is a valid directory input.
        if Path(path).resolve() != project:
            _inside_project(path, project, "source")


def _read_options(form):
    return dict(detector_shape=form.detector_shape, raw_dtype=form.raw_dtype,
                raw_header_skip=form.raw_header_skip, rotation=0)


def plan_native_stitch_outputs(form, project, *, resolution=None, cancelled=None, progress=None):
    """Every output of a Stitch Run, named and in order, before any is prepared (the maintainer, 2026-12-01: "it
    makes sense to do per scan checks as they are processed"; ruling 12 keeps today's names, Append targets and
    collision checks, which need this one source search up front). Only what every output shares is checked here:
    the paths, the output names and their collisions (``_families``), and the calibration and its assets. Each
    output's metadata, request and existing file are checked at its own turn (``prepare_native_stitch_tool`` with
    ``planned_output``). ``resolution``: the page's own search of this selection, reused when still current."""
    _check_native_paths(form, project)
    if resolution is None:
        resolution = resolve_stitch_sources(form.source_selection, _read_options(form), cancelled=cancelled,
                                            progress=progress, collect_refusals=True)
    if resolution.pending:
        from xrd_tools.sources.point_images import PointImagesRequired
        raise PointImagesRequired(resolution.pending[0])
    if len(resolution.planned) != len(resolution.groups):
        raise ValueError("the source search did not keep each output's planned group")
    # every intended output in its place: the good groups, and those the search refused (the maintainer's
    # "Per-output inventory": each keeps its number, its required scans and its name)
    places = resolution.places or tuple(range(len(resolution.groups)))
    entries = sorted([(place, group, names, "") for place, group, names in zip(
        places, resolution.planned, resolution.names, strict=True)]
        + [(place, group, None, reason) for place, group, reason in resolution.refused], key=lambda entry: entry[0])
    if not entries:
        return StitchOutputPlan((), resolution.skipped)
    families, automatic = _entry_families(form, entries, resolution.skipped, project)
    capture_native_stitch_plan(form, project, form.gi)  # the shared calibration, checked once before any output
    total = len(entries)
    return StitchOutputPlan(tuple(
        StitchPlannedOutput(index, total, group, family, is_automatic, refusal=reason,
                            label=planned_group_label(group))
        for index, ((_place, group, _names, reason), family, is_automatic) in enumerate(
            zip(entries, families, automatic, strict=True))), resolution.skipped)


def _planned_combined(group):
    """A planned group of more than one source (several scans, or several files): one output combining them."""
    return len({(str(member.path.resolve()), member.key if member.kind.name == "SPEC" else None)
                for member in group.members}) > 1


def _entry_families(form, entries, skipped, project):
    """Each intended output's family, bound to its place before any is prepared: an explicit name by its place among
    the outputs (refused ones included, so a refused output never shifts the names after it), an automatic one from
    its lowered group, and "" for a refused output with no name it can be given yet. Collisions are checked over every
    named output before the first write. A naming refusal concerns every output and stops the Run, as before."""
    from .stitch_values import StitchToolPreflightRefused

    def refused(code, message):
        if skipped:
            message += ". Skipped scans: " + "; ".join(f"{Path(path).relative_to(project)} · scan {scan}: {reason}"
                                                        for path, scan, reason in skipped)
        return StitchToolPreflightRefused(code, message)

    explicit = list(form.output_families or ("",) * len(entries))
    if len(explicit) != len(entries):
        raise refused("OUTPUT_FAMILY_COUNT_MISMATCH",
            "Enter one result name per output, separated by ; (blank names are automatic)")
    if form.output_family:
        combined = [i for i, (_place, group, _names, _reason) in enumerate(entries) if _planned_combined(group)]
        if len(entries) == 1:
            explicit[0] = form.output_family
        elif len(combined) == 1:
            explicit[combined[0]] = form.output_family
        else:
            raise refused("OUTPUT_FAMILY_COUNT_MISMATCH",
                "For multiple outputs, enter result names in output order separated by ;")
    families, seen = [], set()
    for index, ((_place, group, names, _reason), name) in enumerate(zip(entries, explicit), 1):
        if not name and names is not None:  # as Int names a result: the scan's name, _gi for grazing incidence
            name = _automatic_family(form, names)
            if _planned_combined(group) and not is_artifact_family(name):
                raise refused("OUTPUT_FAMILY_REQUIRED",
                    f"Output {index} combines sources and its automatic name {name!r} is not a "
                    "result name of at most 80 characters; enter one under Advanced · Result names")
        if name:
            if not is_artifact_family(name):
                raise refused("OUTPUT_FAMILY_INVALID",
                    f"Output {index} name {name!r} is invalid; choose a readable name of at most 80 characters")
            if name.casefold() in seen:
                raise refused("OUTPUT_FAMILY_COLLISION",
                    f"Multiple outputs use {name!r}; choose distinct result names")
            seen.add(name.casefold())
        families.append(name)
    return tuple(families), tuple(not name for name in explicit)


def _plan_key(gi):
    return None if gi is None else repr(gi)


def prepare_native_stitch_tool(form, project, *, live_handoff=None, cancel_token=None, planned_output=None):
    """The exact requests of a native Stitch form: every output's (headless callers, strict: a refused output
    refuses the whole preparation), Live's one handoff's, or a Run's one planned output's at its turn
    (``planned_output``, a ``StitchPlannedOutput``: its group only, its family and its place)."""
    from .stitch_values import (
        StitchSharedSetupRefused, StitchToolPreflight, StitchToolPreflightRefused, _PREFLIGHT_FACTORY,
    )
    from .live_scans import (
        LiveHandoffChanged, live_output_current, observe_live_target, require_current_handoff,
        require_native_members, snapshot_member,
    )

    cancelled = None if cancel_token is None else cancel_token.is_set
    if planned_output is not None and (live_handoff is not None or type(planned_output) is not StitchPlannedOutput):
        raise TypeError("a planned Stitch output is prepared alone, outside Live")
    if planned_output is not None and not planned_output.family:  # refused in the search before it had a name
        raise StitchToolPreflightRefused("OUTPUT_NAME_UNAVAILABLE",
                                         planned_output.refusal or "this output could not be named")
    try:
        require_current_handoff(live_handoff, cancelled=cancelled)
    except LiveHandoffChanged as error:
        raise StitchToolPreflightRefused(error.code, str(error)) from error
    _check_native_paths(form, project, planned_output=planned_output)
    if planned_output is not None:  # a typed scan the search did not find is checked again: a SPEC file may grow
        from .stitch_sources import _spec_key, list_spec_scans
        absent = [token for token, present in planned_output.group.spec_searches if not present]
        if absent:
            path = planned_output.group.paths[0]
            keys = set(list_spec_scans(path))
            missing = [token for token in absent if _spec_key(token) not in keys]
            if missing:
                raise StitchToolPreflightRefused("SOURCE_GROUP_REFUSED", f"{path.name}: scan {missing[0]} is not present")
    output_dir = Path(form.output_path).parent
    read_options = _read_options(form)
    planned_group = (live_handoff.group if live_handoff is not None
                     else None if planned_output is None else planned_output.group)
    try:
        resolution = resolve_stitch_sources(
            form.source_selection, read_options,
            **({} if planned_group is None else {"planned_group": planned_group, "cancelled": cancelled}))
    except InterruptedError:
        raise
    except (OSError, ValueError, LookupError) as error:
        if planned_output is not None:  # this output's own group cannot be lowered whole at its turn: refused
            raise StitchToolPreflightRefused("SOURCE_GROUP_REFUSED", str(error)) from error
        if live_handoff is None:
            raise
        raise StitchToolPreflightRefused("LIVE_HANDOFF_CHANGED", str(error)) from error
    if resolution.pending:
        from xrd_tools.sources.point_images import PointImagesRequired
        raise PointImagesRequired(resolution.pending[0])
    if not resolution.groups:
        return StitchToolPreflight(form, None, None, _PREFLIGHT_FACTORY,
                                   requests=(), skipped=resolution.skipped)
    if planned_output is None:
        families, _ = _families(form, resolution, project)
        offset = 0
    else:
        family = planned_output.family
        if planned_output.automatic_family:
            current_family = _automatic_family(form, resolution.names[0])
            if current_family != family:
                raise StitchToolPreflightRefused("OUTPUT_NAME_CHANGED",
                    f"Output {planned_output.index + 1} ({family}) now names {current_family}; run again")
        families, offset = (family,), planned_output.index
    # Metadata is loaded once per exact source. The table is reused without
    # changing membership when a scan appears in more than one output group.
    tables = {}
    for ordinal, spec in enumerate(spec for group in resolution.groups for spec in group):
        cache_key = (str(spec.uri), spec.entry, str(spec.options))
        if cache_key not in tables:
            table = run_metadata_table(MetadataTablePlan(spec),
                **({} if live_handoff is None else {"live_member": snapshot_member(live_handoff, ordinal),
                                                    "cancel_token": cancel_token}))
            if table.disposition is not AnalysisDisposition.COMPLETED:
                raise StitchToolPreflightRefused(table.code or "SOURCE_PREFLIGHT_REFUSED",
                    f"Source metadata could not be admitted: {spec.uri} (entry {spec.entry or '-'}, scan {spec.options.get('scan', '-')})",
                    diagnostics=table.diagnostics)
            tables[cache_key] = (spec, table)
    kind = AnalysisArtifactKind.STITCH_2D if form.mode == "2d" else AnalysisArtifactKind.STITCH_1D
    requests, preview_members, warnings = [], [], []
    if form.allow_extrapolation:
        warnings.append("XU calibration extrapolation allowed: accuracy outside the validated motor range is unverified.")
    grazing_note, unrecorded_by_output = len(warnings), []
    cached, plans = {}, {}
    for group, family in zip(resolution.groups, families):
        # C2: this output's own scans decide its sample circles; outputs sharing them share one captured plan
        gi, unrecorded = _recorded_gi(
            form.gi, tuple(tables[(str(spec.uri), spec.entry, str(spec.options))] for spec in group))
        unrecorded_by_output.append((family, unrecorded))
        key = _plan_key(gi)
        if key not in plans:
            try:
                plans[key] = capture_native_stitch_plan(form, project, gi)
            except (OSError, ValueError, XuRuntimeUnsupported, XuStitchScienceRefused) as error:
                if planned_output is None or planned_output.total == 1:
                    raise
                code = getattr(error, "code", "STITCH_SETUP_UNAVAILABLE")
                reason = str(error).removeprefix(f"{code}: ")
                raise StitchSharedSetupRefused(code, reason if reason != code else None) from error
        plan, motors, energy_name = plans[key]
        receipts = []
        for spec in group:
            cache_key = (str(spec.uri), spec.entry, str(spec.options), motors)
            if cache_key not in cached:
                table = tables[cache_key[:3]][1]
                selected = form.frame_selector.select(table.labels)
                selectors = tuple(MetadataColumnSelector(str(name)) for name in motors)
                selectors += () if form.monitor_selector is None else (form.monitor_selector,)
                foil = form.foil_normalization  # the columns a foil choice reads
                # NORMALIZATION-TRANSM-1229: a scan recording its transmission (its own columns say so) reads it, never
                # its foil column; the others their foil column, as before
                recorded = _records_transmission(spec, table, foil)
                selectors += () if foil is None else tuple(selector for selector in (
                    foil.transmission_selector if recorded else foil.foil_selector, foil.exposure_selector)
                    if selector is not None)
                names = tuple(column.name for column in table.columns)
                if names.count(energy_name) > 1:
                    raise StitchToolPreflightRefused("AMBIGUOUS_METADATA_SELECTOR", "Energy must be unique")
                if energy_name in names:
                    selectors += (MetadataColumnSelector(energy_name),)
                selectors = tuple(sorted({(s.name, s.occurrence): s for s in selectors}.values(),
                                         key=lambda s: (s.name, s.occurrence)))
                missing = tuple(s.name for s in selectors if names.count(s.name) <= s.occurrence)
                if missing:
                    raise StitchToolPreflightRefused("MISSING_REQUIRED_METADATA",
                        f"{spec.uri} (entry {spec.entry or '-'}, scan {spec.options.get('scan', '-')}): "
                        f"missing required column(s): {', '.join(missing)}")
                cached[cache_key] = ModuleSourceReceipt.from_metadata_table(table,
                    kind=ModuleKind.STITCH, selected_labels=selected, resolved_selectors=selectors,
                    fresh=True)  # read just above, in this check
            receipt = cached[cache_key]
            receipts.append(receipt)
        target = resolve_finite_output_target(output_dir, family, operation_token=f"stitch-{form.mode}")
        observed_target = None if live_handoff is None else observe_live_target(target)
        refusal = (analysis_output_refusal(target, kind)
                   if form.overwrite is AnalysisArtifactOverwrite.REPLACE else None)
        if refusal is not None:  # what the run's Replace would refuse, before any integration
            error = StitchToolPreflightRefused("OUTPUT_NOT_PREVIOUS_ANALYSIS",
                                             f"Output {offset + len(requests) + 1} ({family}): {refusal}")
            error.live_blocked_target = observed_target
            raise error
        output = ModuleOutputRequest(target, kind, form.overwrite, artifact_family=family)
        try:
            source = receipts[0] if len(receipts) == 1 else ModuleSourceGroupReceipt.from_members(
                tuple(receipts), kind=ModuleKind.STITCH)
            # the tables this check admitted, reused rather than read again (PERF-STITCH-1)
            admitted = tuple(tables[(str(spec.uri), spec.entry, str(spec.options))][1] for spec in group)
            require_native_members(live_handoff, receipts)
            require_current_handoff(live_handoff, cancelled=cancelled)
            request = prepare_stitch_operation(source, output, plan, project_root=project,
                                               tables=admitted if len(admitted) > 1 else admitted[0])
            object.__setattr__(request, "live_handoff", live_handoff)
            from xrd_tools.analysis.stitch_native import native_frame_members
            members = tuple(native_frame_members(request))
            if gi is not None:  # every frame's sample normal suits the pyFAI sample orientation
                for item in request.manifest.contributions:
                    gi.pyfai_angles(gi.normal({name: value for name, _occurrence, value in item.values}))
        except (ValueError, TypeError) as error:
            count = sum(len(receipt.selected_labels) for receipt in receipts)
            code = getattr(error, "code", "STITCH_PREFLIGHT_REFUSED")
            reason = str(error)
            if code == "MANIFEST_BYTE_LIMIT_EXCEEDED":
                reason = "source manifest exceeds 512 KiB; reduce scans or frames in this output"
            elif "analysis provenance exceeds the bounded input size" in reason:
                reason = "provenance exceeds 1 MiB; reduce scans or frames in this output"
            elif len(receipts) > 256:
                reason = "a grouped result supports at most 256 source entries"
            raise StitchToolPreflightRefused(code,
                f"Output {offset + len(requests) + 1} ({family}), {len(receipts)} sources, {count} frames: "
                f"{reason}") from error
        requests.append(request)
        preview_members.append(members)
        energy = request.provenance['plan'].get('energy_selection')
        if energy is not None and energy['disagreement']:
            warnings.append(f"{family}: metadata energy {energy['source_energy_eV']:.1f} eV overrides "
                f"calibration energy {energy['calibration_energy_eV']:.1f} eV; "
                f"fitted offset {energy['fitted_energy_offset_eV']:+.1f} eV retained")
        warning = _affine_geometry_warning(request)
        if warning is not None:
            warnings.append(warning)
        from xrd_tools.analysis.stitch_native import detector_image_warnings
        # the shared dark and flat check's (detector-aware), as RSM's Preview lists them: each once
        warnings.extend(item for item in detector_image_warnings(
            getattr(request.plan, "_dark_receipt", None), getattr(request.plan, "_flat_receipt", None))
            if item not in warnings)
    noted = [(family, roles) for family, roles in unrecorded_by_output if roles]
    alone = planned_output is not None and planned_output.total > 1  # one of a Run's outputs: named
    if noted and not alone and len({roles for _family, roles in unrecorded_by_output}) == 1:  # all alike: said once
        warnings.insert(grazing_note, f"Grazing: no selected scan records {', '.join(noted[0][1])}; read as 0")
    elif noted:
        warnings[grazing_note:grazing_note] = [f"Grazing: no scan of {family} records {', '.join(roles)}; read as 0"
                                               for family, roles in noted]
    unchanged = []
    for index, request in enumerate(requests):
        current, revision = live_output_current(
            live_handoff, request.module.output.target, lambda: stitch_output_current(request))
        if live_handoff is not None:
            object.__setattr__(request, "live_target_revision", revision)
        if current:
            unchanged.append(index)
    return StitchToolPreflight(form, requests[0], None, _PREFLIGHT_FACTORY,
                               requests=tuple(requests), skipped=resolution.skipped,
                               preview_members=tuple(preview_members), warnings=tuple(warnings),
                               unchanged=tuple(unchanged))
