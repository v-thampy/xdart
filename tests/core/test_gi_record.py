"""GI-CORRECTIONS-1222 stage 2b-2a: the label-indexed GI correction record, through the real NeXus sink and writer.

Frozen oracle rows (DESIGN.md v2.1, section 10, with the applied-state checkpoint in IMPL_PROGRESS.md): I9 (the record:
the bound spec, frame_index-aligned typed columns with units and missing semantics, model, criterion, conventions,
schema-as-code; inactive Runs write none; an invalid record refuses; a legacy record loads), O10's record half (theta
and the physical incidence per frame, different at t != 0), I4's applied-state half (each output its own state,
incl. a companion), and the frame facts landing with the data rows (a cancelled Run).
"""
from __future__ import annotations

from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from xrd_tools.core.containers import PONI
from xrd_tools.integrate.calibration import poni_to_integrator
from xrd_tools.reduction import (
    CancelToken, Frame, GIMode, Integration1DPlan, Integration2DPlan, NexusSink, ReductionPlan, Scan, run_reduction,
)

SHAPE = (195, 487)
WAVELENGTH = 1.0e-10
ENERGY_EV = 1.239841984e-6 / WAVELENGTH
CXRO_SI = (4.88892465e-06, 7.37899413e-08)
CXRO_HFO2 = (1.51052745e-05, 1.90960441e-06)
THETAS = (0.15, 0.2, 0.25)


def _scan(angles=THETAS) -> Scan:
    poni = PONI(dist=0.15, poni1=0.012, poni2=0.04, wavelength=WAVELENGTH, detector="Pilatus100k")
    rng = np.random.default_rng(7)
    frames = [Frame(i, image=rng.poisson(60, SHAPE).astype(float) + 5.0, metadata={"th": angle})
              for i, angle in enumerate(angles)]
    return Scan("gi", frames, poni=poni, integrator=poni_to_integrator(poni))


def _typed(delta, beta):
    from xrd_tools.corrections.optics import OpticalMaterial
    return OpticalMaterial(delta=delta, beta=beta, reference_energy_eV=ENERGY_EV)


def _spec(**kw):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    values = dict(film=_typed(*CXRO_HFO2), film_thickness_m=20e-9, substrate=_typed(*CXRO_SI),
                  footprint=Footprint("unbounded"), fresnel=True, absorption=True)
    values.update(kw)
    return GICorrections(**values)


def _plan(spec=None, *, tilt=0.0, companions=False):
    extra = {"enabled_modes_2d": ("qip_qoop", "q_chi")} if companions else {}
    return ReductionPlan(
        integration_1d=Integration1DPlan(npt=40, unit="q_A^-1", radial_range=(0.0, 3.0)),
        integration_2d=Integration2DPlan(npt_rad=30, npt_azim=24, unit="qip_A^-1", radial_range=(-3.0, 3.0),
                                         azimuth_range=(0.0, 3.0)),
        gi=GIMode(incidence_motor="th", mode_1d="q_oop", mode_2d="qip_qoop", method="no", tilt_angle=tilt),
        gi_corrections=spec, extra=extra)


def same_rows(left, right) -> bool:
    """Record rows equal value for value, NaN equal to NaN (the record's missing value: a substrate absent, the
    specular check off)."""
    import math

    def same(a, b):
        return (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)) or a == b
    return len(left) == len(right) and all(
        row_a.keys() == row_b.keys() and all(same(row_a[key], row_b[key]) for key in row_a)
        for row_a, row_b in zip(left, right))


def _write(path, plan, scan=None, **kw):
    sink = NexusSink(path, overwrite=kw.pop("overwrite", True), flush_every=kw.pop("flush_every", None))
    # the GUI's freeze: one axis per output across a variable-angle series, as the record's stacks need
    result = run_reduction(plan, scan or _scan(), sink, executor=1, gi_freeze_mode="scout_union", **kw)
    return result


def _entry(path):
    return h5py.File(path, "r")["entry"]


# ---------------------------------------------------------------------------- I9 + O10: the record

def test_i9_a_corrected_run_writes_the_label_indexed_record(tmp_path):
    from xrd_tools.corrections.grazing import (
        GI_DEPTH_CRITERION, GI_FIELD_MODEL, GI_HORIZON_POLICY, penetration_depth_1e, physical_incidence,
    )
    from xrd_tools.corrections.optics import optical_constants
    from xrd_tools.io.gi_record import GI_RECORD_GROUP, read_gi_record
    from xrd_tools.io.nexus import validate_group_against_schema
    from xrd_tools.io.schema import detect_capabilities
    spec, tilt = _spec(), 7.0
    path = tmp_path / "corrected.nexus"
    result = _write(path, _plan(spec, tilt=tilt))
    assert not result.failed, result.error
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        record = read_gi_record(entry)
        assert validate_group_against_schema(entry[GI_RECORD_GROUP], GI_RECORD_GROUP) == []
        assert {"gi_corrections", "gi_applied_1d", "gi_applied_2d"} <= detect_capabilities(entry)
        units = {name: entry[GI_RECORD_GROUP][name].attrs["units"] for name in ("theta", "energy", "depth_1e")}
    assert record.labels == (0, 1, 2)
    assert record.spec == spec
    assert record.header["model"] == GI_FIELD_MODEL
    assert record.header["depth_criterion"] == GI_DEPTH_CRITERION
    assert record.header["horizon_policy"] == GI_HORIZON_POLICY
    conventions = json.loads(record.header["conventions"])
    assert (conventions["tilt_deg"], conventions["sample_orientation"]) == (tilt, 1)
    assert conventions["exit_angle_convention"] == "xdart_reflection_qoop_v1"
    assert record.header["film_optics_origin"] == f"typed delta and beta at {ENERGY_EV:g} eV"
    assert units == {"theta": "deg", "energy": "eV", "depth_1e": "m"}
    film, substrate = optical_constants(spec.film, ENERGY_EV), optical_constants(spec.substrate, ENERGY_EV)
    for label, theta in enumerate(THETAS):
        row = record.row(label)
        incidence = physical_incidence(np.radians(theta), np.radians(tilt))
        assert row["theta"] == theta and row["tilt"] == tilt
        # O10's record half: theta and the physical incidence are both persisted, and differ at t != 0
        assert row["incidence"] == pytest.approx(np.degrees(incidence), rel=1e-12) and row["incidence"] != theta
        assert row["energy"] == pytest.approx(ENERGY_EV, rel=1e-12)
        assert (row["film_delta"], row["film_beta"]) == (film.delta, film.beta)
        assert (row["substrate_delta"], row["substrate_beta"]) == (substrate.delta, substrate.beta)
        assert row["film_critical_angle"] == pytest.approx(np.degrees(np.sqrt(2 * film.delta)), rel=1e-12)
        assert row["depth_1e"] == pytest.approx(penetration_depth_1e(incidence, film), rel=1e-12)
        assert row["footprint"] == pytest.approx(1.0 / np.sin(incidence), rel=1e-12)
        assert row["below_horizon"] > 0


def test_i9_missing_values_and_an_unevaluated_horizon_are_explicit(tmp_path):
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    from xrd_tools.io.gi_record import read_gi_record
    path = tmp_path / "footprint.nexus"
    assert not _write(path, _plan(GICorrections(footprint=Footprint("unbounded")))).failed
    with h5py.File(path, "r") as handle:
        record = read_gi_record(handle["entry"])
    row = record.row(0)
    assert all(np.isnan(row[name]) for name in ("film_delta", "film_beta", "film_critical_angle", "substrate_delta",
                                               "substrate_beta", "substrate_critical_angle", "depth_1e"))
    assert row["below_horizon"] == -1  # no optical factor: exit angles were not evaluated
    assert record.header["film_optics_origin"] == record.header["substrate_optics_origin"] == ""
    assert "NaN" in record.header["missing"] and "-1" in record.header["missing"]


def test_i9_inactive_and_uncorrected_runs_write_no_record(tmp_path):
    from xrd_tools.io.gi_record import GI_APPLIED_ATTR, GI_RECORD_GROUP, read_gi_record
    for name, spec in (("off", None), ("inactive", _spec(footprint=_spec().footprint.__class__("off"),
                                                       fresnel=False, absorption=False))):
        path = tmp_path / f"{name}.nexus"
        assert not _write(path, _plan(spec)).failed
        with h5py.File(path, "r") as handle:
            entry = handle["entry"]
            assert read_gi_record(entry) is None and GI_RECORD_GROUP not in entry
            assert GI_APPLIED_ATTR not in entry["integrated_1d"].attrs
            assert GI_APPLIED_ATTR not in entry["integrated_2d"].attrs


def test_i9_an_invalid_record_refuses_and_a_legacy_record_loads(tmp_path):
    from xrd_tools.io.frame_view import FrameViewReader
    from xrd_tools.io.gi_record import GI_RECORD_GROUP, GIRecordError, read_gi_record
    path = tmp_path / "corrected.nexus"
    assert not _write(path, _plan(_spec())).failed
    with FrameViewReader(path) as reader:  # a corrected record still reads as an ordinary processed scan
        assert reader.read(1).intensity_1d is not None
    breaks = (
        ("spec", lambda g: g.attrs.__setitem__("spec", g.attrs["spec"].replace('"fresnel":true', '"fresnel": true'))),
        ("model", lambda g: g.attrs.__setitem__("model", "another_model")),
        ("column", lambda g: g.__delitem__("depth_1e")),
        ("units", lambda g: g["energy"].attrs.__setitem__("units", "keV")),
        ("version", lambda g: g.attrs.__setitem__("version", 2)),
    )
    for name, damage in breaks:
        broken = tmp_path / f"broken-{name}.nexus"
        broken.write_bytes(path.read_bytes())
        with h5py.File(broken, "r+") as handle:
            damage(handle["entry"][GI_RECORD_GROUP])
        with h5py.File(broken, "r") as handle, pytest.raises(GIRecordError):
            read_gi_record(handle["entry"])
    legacy = tmp_path / "legacy.nexus"
    assert not _write(legacy, _plan(None)).failed
    with h5py.File(legacy, "r") as handle:
        assert read_gi_record(handle["entry"]) is None


# ---------------------------------------------------------------------------- I4: each output's applied state

def test_i4_each_output_group_carries_its_own_applied_state(tmp_path):
    from xrd_tools.io.gi_record import read_applied_state
    from xrd_tools.io.schema import mode_subgroup_name
    spec = _spec()
    path = tmp_path / "companions.nexus"
    assert not _write(path, _plan(spec, companions=True)).failed
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        states = {name: read_applied_state(entry[name]) for name in
                  ("integrated_1d", "integrated_2d", f"integrated_2d/{mode_subgroup_name('q_chi')}")}
    for name, state in states.items():
        assert state["spec_digest"] == spec.digest(), name
        assert (state["fresnel"], state["absorption"], state["footprint"]) == ("applied",) * 3, name
        assert state["refraction"] == "disabled" and state["horizon"] == "applied", name
    footprint_only = tmp_path / "footprint.nexus"
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    only = GICorrections(footprint=Footprint("unbounded"))
    assert not _write(footprint_only, _plan(only)).failed
    with h5py.File(footprint_only, "r") as handle:
        state = read_applied_state(handle["entry"]["integrated_1d"])
    assert (state["footprint"], state["fresnel"], state["absorption"], state["horizon"]) == (
        "applied", "disabled", "disabled", "disabled")


def test_i4_one_output_group_never_holds_rows_of_two_states(tmp_path):
    def authored(spec):  # one authored q_oop grid for every plan (a corrected Auto grid is frozen differently, L4)
        plan = _plan(spec)
        return replace(plan, integration_1d=replace(plan.integration_1d, azimuth_range=(0.0, 3.0)))
    path = tmp_path / "corrected.nexus"
    assert not _write(path, authored(_spec()), _scan(THETAS[:2])).failed
    other = _spec(footprint=_spec().footprint.__class__("off"))
    # the same angles, relabelled, on the same authored grid: only the GI state differs
    later = Scan("gi", [replace(frame, index=frame.index + 2) for frame in _scan(THETAS[:2]).frames],
                 poni=_scan().poni, integrator=_scan().integrator)
    for plan in (authored(other), authored(None)):
        with pytest.raises(Exception, match="holds rows of another GI correction state"):
            result = _write(path, plan, later, overwrite=False)
            if result.failed:
                raise RuntimeError(str(result.error))


# ---------------------------------------------------------------------------- the facts land with the data rows

def test_the_facts_land_with_their_data_rows_when_a_run_is_cancelled(tmp_path):
    from xrd_tools.io.gi_record import read_gi_record
    path = tmp_path / "cancelled.nexus"
    token = CancelToken()

    def progress(update):
        if getattr(update, "completed", 0) >= 1:
            token.cancel()
    submitted = _scan(THETAS * 3)
    _write(path, _plan(_spec()), submitted, flush_every=1, cancel_token=token, progress_cb=progress)
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        published = {int(v) for v in entry["integrated_1d/frame_index"][()]}
        published |= {int(v) for v in entry["integrated_2d/frame_index"][()]}
        record = read_gi_record(entry)
    # the cancel took effect (fewer frames published than submitted), and every published label has its facts row
    assert token.cancelled
    assert 0 < len(published) < len(submitted.frames)
    assert published <= set(record.labels)


# ---------------------------------------------------------------------------- not yet in Int: refused, never silent

# ---------------------------------------------------------------------------- I6's dropped-mode half (no refraction)

@pytest.mark.parametrize("dropped", [1, 0])
def test_a_dropped_output_keeps_its_frame_facts_and_its_group_state(tmp_path, dropped):
    """A corrected frame whose outputs drop (every intensity NaN) keeps its facts row and has no data row; the output
    group keeps its applied state, whether the dropped frame is in the middle or the first (the group is then created,
    and stamped, by the next published frame)."""
    from xrd_tools.io.gi_record import GI_APPLIED_ATTR, read_applied_state, read_gi_record
    spec = _spec()
    scan = _scan()
    scan.frames[dropped].image = np.full(SHAPE, np.nan)
    path = tmp_path / f"dropped-{dropped}.nexus"
    from xrd_tools.core.strictness import StrictPolicy
    # the GUI's per-frame policy: an unusable frame's outputs drop instead of aborting the Run
    assert not _write(path, _plan(spec), scan, strict=StrictPolicy.graceful()).failed
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        record = read_gi_record(entry)
        labels_1d = tuple(int(v) for v in entry["integrated_1d/frame_index"][()])
        state = read_applied_state(entry["integrated_1d"])
        assert GI_APPLIED_ATTR in entry["integrated_2d"].attrs
    assert record.labels == (0, 1, 2)
    assert labels_1d == tuple(label for label in (0, 1, 2) if label != dropped)
    assert state["spec_digest"] == spec.digest() and state["fresnel"] == "applied"
    assert record.row(dropped)["theta"] == THETAS[dropped]


# ---------------------------------------------------------------------------- a formula spec, through the real sink

def test_a_formula_spec_records_its_tables_and_refuses_without_xrayutilities(tmp_path, monkeypatch):
    pytest.importorskip("xrayutilities")
    import sys
    from xrd_tools.corrections.optics import OpticalInputError, OpticalMaterial
    from xrd_tools.io.gi_record import GI_RECORD_GROUP, read_gi_record
    spec = _spec(film=OpticalMaterial(formula="HfO2", density_g_cm3=9.68),
                 substrate=OpticalMaterial(formula="Si", density_g_cm3=2.33))
    path = tmp_path / "formula.nexus"
    assert not _write(path, _plan(spec)).failed
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        record = read_gi_record(entry)
        library = entry[GI_RECORD_GROUP].attrs["optics_library"]
    assert record.header["film_optics_origin"] == ("xrayutilities (Kissel RTAB tables): formula HfO2, 9.68 g/cm3, "
                                                   "at each frame's energy")
    assert str(library).startswith("xrayutilities ")  # provenance only: an upgrade never changes the compared header
    assert all(np.isfinite(record.row(label)["film_delta"]) for label in record.labels)
    monkeypatch.setitem(sys.modules, "xrayutilities", None)
    with pytest.raises(OpticalInputError, match="needs xrayutilities"):
        _write(tmp_path / "no-xu.nexus", _plan(spec))
