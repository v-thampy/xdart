"""GI-CORRECTIONS-1222: the grazing-incidence correction record of a processed scan.

``entry/reduction/gi_corrections`` holds one row per frame that a Run with GI correction science reduced, published or
not, indexed by the frame label (``frame_index``). The writer adds the rows with the frame's data rows, in the same row
transaction. The group's attributes name the Run's bound correction spec, the field model, the depth criterion, the
horizon policy, the optics origins, the missing-value rule and the coordinate conventions.

Each output's applied state is one attribute, ``gi_corrections_applied``, on that output's own data group
(``integrated_1d``, ``integrated_2d`` or ``integrated_2d/<mode>``), stamped when the group is created and checked on
every later row. A Reintegrate that replaces a dimension recreates that dimension's groups, with their new state; the
common record and the other dimension are left as they are. An output that was requested but not published for a frame
has no row for that label in its group. An output never requested has no group and is absent from the Run's
configuration. An inactive or Standard-geometry Run writes neither the group nor the attribute.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import json
import math
from typing import Any, Mapping

import numpy as np

GI_RECORD_GROUP = "reduction/gi_corrections"
GI_APPLIED_ATTR = "gi_corrections_applied"
GI_RECORD_SCHEMA = "xdart.gi-corrections-record"
GI_RECORD_VERSION = 1
GI_APPLIED_SCHEMA = "xdart.gi-corrections-applied"
GI_APPLIED_VERSION = 1

#: The typed, frame_index-aligned columns: (name, dtype, units).
GI_RECORD_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("theta", "float64", "deg"),
    ("tilt", "float64", "deg"),
    ("incidence", "float64", "deg"),
    ("energy", "float64", "eV"),
    ("film_delta", "float64", "1"),
    ("film_beta", "float64", "1"),
    ("film_critical_angle", "float64", "deg"),
    ("substrate_delta", "float64", "1"),
    ("substrate_beta", "float64", "1"),
    ("substrate_critical_angle", "float64", "deg"),
    ("depth_1e", "float64", "m"),
    ("footprint", "float64", "1"),
    ("below_horizon", "int64", "pixels"),
    # the specular check (C1a, advisory): the implied physical incidence, its offset from the recorded one, and why
    ("specular_incidence", "float64", "deg"),
    ("specular_offset", "float64", "deg"),
    ("specular_reason", "int64", "1"),
)
GI_RECORD_MISSING = ("NaN: not applicable (no film: film_* and depth_1e; no substrate: substrate_*); below_horizon -1: "
                     "exit angles not evaluated (no optical factor and no refraction); specular_reason -1: the check "
                     "is off, else the index of found, off_detector, empty_window, zero_background, below_threshold, "
                     "invalid_core, masked_core, saturated_core, unsupported_centroid (specular_incidence and "
                     "specular_offset NaN unless found)")
#: What theta, tilt, the physical incidence and frame_index mean in this record.
GI_RECORD_CONVENTIONS_TEXT = (
    "theta is the Run's incidence angle (its motor or Manual value), tilt the in-plane tilt about the beam, both pyFAI's "
    "fiber pose; incidence is the physical incidence asin(sin(theta) cos(tilt)) onto the sample surface; angles in "
    "degrees; frame_index is the published frame label")
_HEADER_TEXT_KEYS = ("schema", "spec", "model", "depth_criterion", "horizon_policy", "film_optics_origin",
                     "substrate_optics_origin", "conventions", "missing")
_STATES = {"applied", "disabled", "inapplicable"}


class GIRecordError(ValueError):
    """A GI correction record or applied state that is absent where required, malformed, or inconsistent."""


@dataclass(frozen=True)
class GIRecordWrite:
    """What one ``RecordWrite`` carries for the GI correction record.

    ``header`` is the Run's group attributes (one object per Run), ``row`` the frame's facts, and ``applied_1d`` /
    ``applied_2d`` the applied-state text of this record's own 1-D and 2-D outputs (None where it has none).
    """

    header: Mapping[str, Any]
    row: Mapping[str, float | int]
    applied_1d: str | None = None
    applied_2d: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.header, Mapping) or set(self.header) != set(_HEADER_TEXT_KEYS) | {"version"}:
            raise GIRecordError("a GI record header has an unsupported keyset")
        if not isinstance(self.row, Mapping) or set(self.row) != {name for name, _dtype, _units in GI_RECORD_COLUMNS}:
            raise GIRecordError("a GI record row has an unsupported keyset")
        for name in ("applied_1d", "applied_2d"):
            value = getattr(self, name)
            if value is not None and type(value) is not str:
                raise GIRecordError(f"{name} must be applied-state text or None")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def material_origin(material: Any) -> str:
    """Where a material's optical constants come from, for the record (its value at each frame is in the columns).

    A formula or crystal needs xrayutilities: without it this refuses with the named fix, before any frame. The
    library's version is not part of this compared text (an upgrade must not refuse every Append): the record keeps it
    in its own ``optics_library`` attribute.
    """
    if material is None:
        return ""
    if material.kind == "typed":
        return f"typed delta and beta at {material.reference_energy_eV:g} eV"
    from xrd_tools.corrections.optics import _xrayutilities  # noqa: PLC0415
    _xrayutilities()
    what = (f"formula {material.formula}, {material.density_g_cm3:g} g/cm3" if material.kind == "formula"
            else f"predefined {material.crystal}")
    return f"xrayutilities (Kissel RTAB tables): {what}, at each frame's energy"


def optics_library(spec: Any) -> str:
    """The optical-constants library and its version a formula or crystal used ("" for typed optics only)."""
    if not any(material is not None and material.kind != "typed" for material in (spec.film, spec.substrate)):
        return ""
    from xrd_tools.corrections.optics import _xrayutilities  # noqa: PLC0415
    return f"xrayutilities {_xrayutilities().__version__}"


def gi_record_header(spec: Any, gi: Any) -> dict[str, Any]:
    """The Run's record attributes: ``spec`` is its bound ``GICorrections``, ``gi`` its ``GIMode``."""
    from xrd_tools.corrections.grazing import (  # noqa: PLC0415
        GI_DEPTH_CRITERION,
        GI_FIELD_MODEL,
        GI_HORIZON_POLICY,
        GI_REFRACTION_CONVENTION,
    )
    conventions = {"pose": GI_RECORD_CONVENTIONS_TEXT, "sample_orientation": int(gi.sample_orientation),
                   "tilt_deg": float(gi.tilt_angle), "exit_angle_convention": str(gi.gi_exit_angle_convention)}
    if spec.refraction:  # the coordinates a refracted output was binned on (DESIGN §3.5)
        conventions["refraction"] = GI_REFRACTION_CONVENTION
    return {
        "schema": GI_RECORD_SCHEMA, "version": GI_RECORD_VERSION, "spec": _canonical(spec.to_dict()),
        "model": GI_FIELD_MODEL, "depth_criterion": GI_DEPTH_CRITERION, "horizon_policy": GI_HORIZON_POLICY,
        "film_optics_origin": material_origin(spec.film), "substrate_optics_origin": material_origin(spec.substrate),
        "conventions": _canonical(conventions), "missing": GI_RECORD_MISSING,
    }


def gi_record_row(facts: Mapping[str, Any]) -> dict[str, float | int]:
    """A frame's typed row from its reduction's GI facts (``GIFrameTerms.record()``)."""
    def optics(key: str, field: str) -> float:
        value = facts[key]
        return math.nan if value is None else float(value[field])
    below = facts["below_horizon_pixels"]
    return {
        "theta": float(facts["theta_deg"]), "tilt": float(facts["tilt_deg"]),
        "incidence": float(facts["incidence_deg"]), "energy": float(facts["energy_eV"]),
        "film_delta": optics("film", "delta"), "film_beta": optics("film", "beta"),
        "film_critical_angle": optics("film", "critical_angle_deg"),
        "substrate_delta": optics("substrate", "delta"), "substrate_beta": optics("substrate", "beta"),
        "substrate_critical_angle": optics("substrate", "critical_angle_deg"),
        "depth_1e": math.nan if facts["depth_1e_m"] is None else float(facts["depth_1e_m"]),
        "footprint": float(facts["footprint_factor"]), "below_horizon": -1 if below is None else int(below),
        **_specular_columns(facts.get("specular")),
    }


def _specular_columns(result: Mapping[str, Any] | None) -> dict[str, float | int]:
    """A frame's specular-check columns (``SpecularResult.record()``), or the check-off values."""
    from xrd_tools.corrections.specular import SPECULAR_REASONS  # noqa: PLC0415
    if result is None:
        return {"specular_incidence": math.nan, "specular_offset": math.nan, "specular_reason": -1}
    found = result["reason"] == "found"
    return {"specular_incidence": float(result["implied_incidence_deg"]) if found else math.nan,
            "specular_offset": float(result["offset_deg"]) if found else math.nan,
            "specular_reason": SPECULAR_REASONS.index(result["reason"])}


#: The automatic range keys an output's applied state may name an origin for (L4).
_RANGE_KEYS = frozenset({"radial_range", "azimuth_range", "x_range", "y_range"})
#: The coordinates an output was binned on: measured, refracted, or measured with refraction on and the reason.
GI_COORDINATES = ("measured", "refracted", "refraction does not change q_ip", "measured angles; refraction not applied")


def applied_state_text(applied: Mapping[str, Any], spec: Any) -> str:
    """One output's applied state as canonical text: each factor applied, disabled (off in the spec) or inapplicable
    (on, but not to this output), the coordinates it was binned on, and the spec it describes."""
    def state(on: bool, done: bool) -> str:
        return "applied" if done else "inapplicable" if on else "disabled"
    footprint = spec.footprint.model != "off"
    return _canonical({
        "schema": GI_APPLIED_SCHEMA, "version": GI_APPLIED_VERSION, "spec_digest": spec.digest(),
        "footprint": state(footprint, footprint and applied["footprint"] != "off"),
        "fresnel": state(spec.fresnel, bool(applied["fresnel"])),
        "absorption": state(spec.absorption, bool(applied["absorption"])),
        "refraction": state(spec.refraction, bool(applied["refraction"])),
        "horizon": "applied" if applied["horizon_excluded"] else "disabled",
        "coordinates": str(applied["coordinates"]),
        # where each automatic range came from (L4): "admitted_support" for a corrected output's frozen extent
        "range_origin": {str(key): str(value) for key, value in (applied.get("range_origin") or {}).items()},
    })


def read_applied_state(group: Any) -> dict[str, Any] | None:
    """An output group's decoded applied state, or None when it has none (a Run without GI correction science)."""
    if GI_APPLIED_ATTR not in group.attrs:
        return None
    raw = group.attrs[GI_APPLIED_ATTR]
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    if type(text) is not str:
        raise GIRecordError(f"{group.name} applied GI state is not text")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise GIRecordError(f"{group.name} applied GI state is malformed") from error
    keys = {"schema", "version", "spec_digest", "footprint", "fresnel", "absorption", "refraction", "horizon",
            "coordinates", "range_origin"}
    if (type(value) is not dict or set(value) != keys or value["schema"] != GI_APPLIED_SCHEMA
            or value["version"] != GI_APPLIED_VERSION or _canonical(value) != text
            or any(value[name] not in _STATES for name in ("footprint", "fresnel", "absorption", "refraction"))
            or value["horizon"] not in {"applied", "disabled"} or value["coordinates"] not in GI_COORDINATES
            or type(value["range_origin"]) is not dict
            or any(key not in _RANGE_KEYS or origin != "admitted_support"
                   for key, origin in value["range_origin"].items())):
        raise GIRecordError(f"{group.name} applied GI state is malformed")
    return value


def write_gi_record_rows(entry: Any, header: Mapping[str, Any], labels: tuple[int, ...],
                         rows: tuple[Mapping[str, float | int], ...], *, known_rows: dict[int, int]) -> None:
    """Create the record with its header and first rows, or add and replace rows in it (the same header only)."""
    from xrd_tools.io.nexus import MONOTONIC_ATTR, _upsert_indexed_group  # noqa: PLC0415
    from xrd_tools.io.schema import SCHEMA, local_hard_group_path  # noqa: PLC0415
    if len(labels) != len(rows) or not labels:
        raise GIRecordError("GI record rows must pair one row with each label")
    values = {name: np.asarray([row[name] for row in rows], dtype=dtype) for name, dtype, _units in GI_RECORD_COLUMNS}
    group = local_hard_group_path(entry, GI_RECORD_GROUP, role=GI_RECORD_GROUP)
    if group is None:
        spec = SCHEMA.groups[GI_RECORD_GROUP]
        group = entry.require_group("reduction").create_group(GI_RECORD_GROUP.split("/", 1)[1])
        for key, value in spec.nx_attrs.items():
            group.attrs[key] = value
        for key in _HEADER_TEXT_KEYS:
            group.attrs[key] = str(header[key])
        group.attrs["version"] = np.int64(header["version"])
        # provenance only, never compared: which library version computed a formula's constants
        from xrd_tools.corrections.grazing import GICorrections  # noqa: PLC0415
        group.attrs["optics_library"] = optics_library(GICorrections.from_dict(json.loads(str(header["spec"]))))
        fis = np.asarray(labels, dtype=np.int64)
        group.attrs[MONOTONIC_ATTR] = bool(len(fis) < 2 or np.all(np.diff(fis) > 0))
        # per-frame scalars stay uncompressed: any HDF5 reader opens them without a filter plugin
        group.create_dataset("frame_index", data=fis, maxshape=(None,), chunks=(64,))
        for name, _dtype, units in GI_RECORD_COLUMNS:
            dataset = group.create_dataset(name, data=values[name], maxshape=(None,), chunks=(64,))
            dataset.attrs["units"] = units
        known_rows.clear()
        known_rows.update({int(label): row for row, label in enumerate(labels)})
        return
    if header_of(group) != dict(header):
        raise GIRecordError("this output's GI correction record was written with other settings")
    _upsert_indexed_group(group, frame_indices=labels, values=values, known_rows=known_rows)


def header_of(group: Any) -> dict[str, Any]:
    """A record group's header attributes, exactly as stored."""
    out: dict[str, Any] = {}
    for key in _HEADER_TEXT_KEYS:
        if key not in group.attrs:
            raise GIRecordError(f"the GI correction record lacks its {key}")
        value = group.attrs[key]
        out[key] = value.decode("utf-8") if isinstance(value, bytes) else value
        if type(out[key]) is not str:
            raise GIRecordError(f"the GI correction record's {key} is not text")
    version = group.attrs.get("version")
    if not isinstance(version, (int, np.integer)) or isinstance(version, (bool, np.bool_)):
        raise GIRecordError("the GI correction record's version is malformed")
    out["version"] = int(version)
    return out


@dataclass(frozen=True)
class GIRecord:
    """A verified GI correction record: its header, the bound spec it names, and its columns by label."""

    header: Mapping[str, Any]
    spec: Any
    labels: tuple[int, ...]
    columns: Mapping[str, np.ndarray]

    @cached_property
    def _row_indices(self) -> dict[int, int]:
        return {label: index for index, label in enumerate(self.labels)}

    def row(self, label: int) -> dict[str, float | int]:
        try:
            index = self._row_indices[int(label)]
        except KeyError:
            raise ValueError(f"{label} has no GI correction record row") from None
        return {name: self.columns[name][index].item() for name, _dtype, _units in GI_RECORD_COLUMNS}


def read_gi_record(entry: Any) -> GIRecord | None:
    """The entry's verified GI correction record, or None when the scan has none (a legacy or uncorrected Run).

    Refuses a record whose schema, version, model, spec, columns, dtypes, units or labels are not exactly this
    version's.
    """
    from xrd_tools.corrections.grazing import GI_FIELD_MODEL, GICorrections  # noqa: PLC0415
    from xrd_tools.io.schema import local_hard_dataset, local_hard_group_path  # noqa: PLC0415
    group = local_hard_group_path(entry, GI_RECORD_GROUP, role=GI_RECORD_GROUP)
    if group is None:
        return None
    header = header_of(group)
    if header["schema"] != GI_RECORD_SCHEMA or header["version"] != GI_RECORD_VERSION:
        raise GIRecordError("the GI correction record has an unsupported schema or version")
    if header["model"] != GI_FIELD_MODEL:
        raise GIRecordError(f"the GI correction record names an unknown field model {header['model']!r}")
    try:
        decoded = json.loads(header["spec"])
        spec = GICorrections.from_dict(decoded)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise GIRecordError(f"the GI correction record's spec is malformed: {error}") from error
    if _canonical(spec.to_dict()) != header["spec"] or spec.needs_reference_energy:
        raise GIRecordError("the GI correction record's spec is not a bound, canonical spec")
    if set(group) != {"frame_index"} | {name for name, _dtype, _units in GI_RECORD_COLUMNS}:
        raise GIRecordError("the GI correction record has an unsupported column set")
    labels_node = local_hard_dataset(group, "frame_index", role=f"{GI_RECORD_GROUP}/frame_index")
    if labels_node is None or labels_node.dtype != np.int64 or labels_node.ndim != 1:
        raise GIRecordError("the GI correction record's frame labels are malformed")
    labels = tuple(int(value) for value in np.asarray(labels_node[()]))
    if len(labels) != len(set(labels)):
        raise GIRecordError("the GI correction record's frame labels are malformed")
    columns: dict[str, np.ndarray] = {}
    for name, dtype, units in GI_RECORD_COLUMNS:
        node = local_hard_dataset(group, name, role=f"{GI_RECORD_GROUP}/{name}")
        if node is None:
            raise GIRecordError(f"the GI correction record's {name} column is not a dataset")
        stored = node.attrs.get("units")
        stored = stored.decode("utf-8") if isinstance(stored, bytes) else stored
        if node.dtype != np.dtype(dtype) or node.shape != (len(labels),) or stored != units:
            raise GIRecordError(f"the GI correction record's {name} column is malformed")
        columns[name] = np.asarray(node[()])
    return GIRecord(header=header, spec=spec, labels=labels, columns=columns)


def read_saved_gi_record(target: Any, *, entry: str = "entry") -> GIRecord | None:
    """Read the verified GI correction record from a processed artifact, if present."""
    import h5py  # noqa: PLC0415
    with h5py.File(target, "r") as handle:
        group = handle.get(entry)
        return None if group is None else read_gi_record(group)


def saved_gi_binding(target: Any, *, entry: str = "entry") -> Any:
    """The bound spec ``target``'s verified GI correction record names, or None when it has none (V2-5: an equal-policy
    Append reuses its target's binding). Refuses a malformed record, and an output whose results carry an applied GI
    state without the record that binds it (``GIRecordError``): nothing may be published against an unverified
    binding."""
    import h5py  # noqa: PLC0415
    from xrd_tools.io.schema import local_hard_group_path  # noqa: PLC0415
    with h5py.File(target, "r") as handle:
        group = handle.get(entry)
        record = None if group is None else read_gi_record(group)
        if record is None and group is not None:
            for name in ("integrated_1d", "integrated_2d"):
                output = local_hard_group_path(group, name, role=name)
                nested = () if output is None else tuple(
                    child for child in output.values() if isinstance(child, h5py.Group))
                if any(GI_APPLIED_ATTR in node.attrs for node in (() if output is None else (output, *nested))):
                    raise GIRecordError("this output's GI correction record is missing although its results were "
                                        "corrected; choose Overwrite to reduce it again")
    return None if record is None else record.spec


__all__ = [
    "GI_APPLIED_ATTR",
    "GI_RECORD_COLUMNS",
    "GI_RECORD_GROUP",
    "GIRecord",
    "GIRecordError",
    "GIRecordWrite",
    "applied_state_text",
    "gi_record_header",
    "gi_record_row",
    "read_applied_state",
    "read_gi_record",
    "read_saved_gi_record",
    "saved_gi_binding",
    "write_gi_record_rows",
]
