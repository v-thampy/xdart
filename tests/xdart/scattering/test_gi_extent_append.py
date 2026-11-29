"""GI-CORRECTIONS-1222 stage 4, L4 with A4's strict half (codex/DESIGN-GI-APPEND-AXES.md §2): a corrected output's
automatic grid records its origin, admitted support, on the output's applied state; a reopened Append inside that
extent adopts the grid, and one whose new frames' admitted pixels reach beyond it refuses before the writer opens.

For a corrected exit-angle output the admitted range is [0, top elevation - incidence]: a smaller incidence widens it.
"""
from __future__ import annotations

import h5py
import numpy as np

from tests.xdart.scattering.test_gi_corrections_run import _frame, _intent, _said
from tests.xdart.scattering.test_p1b_output_graph import _TERMINAL, _run_to_terminal


def _optical():
    from tests.xdart.scattering.test_gi_corrections_run import _spec
    return _spec()


def _run(tmp_path, raw, *, mode, request):
    from dataclasses import replace
    intent = _intent(tmp_path, raw, _optical(), mode=mode)
    intent.gi = replace(intent.gi, mode_1d="exit_angle")
    intent.bai_1d_args = {key: value for key, value in intent.bai_1d_args.items()
                          if key not in {"radial_range", "azimuth_range"}}
    executor, identity, events = _run_to_terminal(intent, request_value=request)
    executor.close(identity)
    return [event.kind.name for event in events if event.kind in _TERMINAL], events


def _saved(path):
    from xrd_tools.io.gi_record import read_applied_state, read_gi_record
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        return (tuple(int(v) for v in entry["integrated_1d/frame_index"][()]),
                np.asarray(entry["integrated_1d/axis_1"][()]) if "axis_1" in entry["integrated_1d"] else None,
                read_applied_state(entry["integrated_1d"]), read_gi_record(entry).labels)


def _said_all(events) -> str:
    return _said(events) + " " + " ".join(w for event in events for w in (getattr(event, "warnings", ()) or ()))


def test_l4_a_corrected_auto_output_records_its_origin_and_appends_inside_it(tmp_path):
    """F: the corrected exit-angle profile's applied state names its automatic range's origin (admitted support); an
    Append at an incidence inside the saved extent adopts the grid with the same applied state."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    terminal, events = _run(tmp_path, raw, mode="Overwrite", request=131)
    assert terminal == ["FINISHED"], _said(events)
    output = sorted((tmp_path / "processed").rglob("scanA*.nexus"))[0]
    labels, axis, applied, record_labels = _saved(output)
    assert axis is not None and axis.size == 40  # the saved axis is read, not absent
    assert applied["range_origin"] == {"azimuth_range": "admitted_support"}
    _frame(raw, "scanA", 2, theta=0.3, energy_kev=10.0)
    terminal, events = _run(tmp_path, raw, mode="Append", request=132)
    assert terminal == ["FINISHED"], _said_all(events)
    grown, grown_axis, grown_applied, grown_record = _saved(output)
    assert len(grown) == 3 and len(grown_record) == 3 and grown_applied == applied
    np.testing.assert_array_equal(grown_axis, axis)


def test_l4_an_append_beyond_a_corrected_extent_refuses_before_writing(tmp_path):
    """F (A4's strict half): a new frame at a smaller incidence admits exit angles above the saved corrected extent:
    the Append refuses the target with the mode and the Overwrite reason before the writer opens; the output is
    untouched."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    assert _run(tmp_path, raw, mode="Overwrite", request=133)[0] == ["FINISHED"]
    output = sorted((tmp_path / "processed").rglob("scanA*.nexus"))[0]
    before = output.read_bytes()
    _frame(raw, "scanA", 2, theta=0.1, energy_kev=10.0)
    _terminal, events = _run(tmp_path, raw, mode="Append", request=134)
    said = _said_all(events)  # a directory Run skips a refused target, naming why (as a saved grid it cannot verify)
    assert f"Skipped {output.name}: " in said, said
    assert ("The projected detector coverage of the new grazing-incidence frames extends beyond the saved exit_angle "
            "grid. Choose Overwrite to rebuild this output with all frames.") in said, said
    assert output.read_bytes() == before


def test_l4_a_refracted_auto_grid_is_frozen_at_the_run_s_energy(tmp_path):
    """F: frames at 10 keV against a 12.398 keV PONI: the refracted q_oop profile's automatic grid is the admitted
    extent at the Run's mapping wavelength (the record's 10 keV): some frame fills its first bin and some its last, so
    the grid is neither wider (empty edge bins) nor narrower than the data. (At the PONI's energy the typed optics bound
    at 10 keV would refuse, more than 1 eV away.)"""
    from dataclasses import replace
    from xrd_tools.corrections.grazing import GICorrections
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.15, 0.25)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    base = _optical()
    spec = GICorrections(film=base.film, film_thickness_m=base.film_thickness_m, substrate=base.substrate,
                         footprint=base.footprint, fresnel=base.fresnel, absorption=base.absorption, refraction=True)
    intent = _intent(tmp_path, raw, spec, mode="Overwrite")
    intent.gi = replace(intent.gi, mode_1d="q_oop")
    intent.bai_1d_args = {key: value for key, value in intent.bai_1d_args.items()
                          if key not in {"radial_range", "azimuth_range"}}
    executor, identity, events = _run_to_terminal(intent, request_value=135)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said(events)
    (path,) = sorted((tmp_path / "processed").rglob("scanA*.nexus"))
    from xrd_tools.io.gi_record import read_applied_state
    with h5py.File(path, "r") as handle:
        entry = handle["entry"]
        intensity = np.asarray(entry["integrated_1d/intensity"][()])
        wavelength = float(entry["instrument/monochromator/wavelength"][()])
        applied = read_applied_state(entry["integrated_1d"])
    assert abs(wavelength - 1.239841984) < 1e-9
    assert applied["coordinates"] == "refracted" and applied["range_origin"] == {"azimuth_range": "admitted_support"}
    assert np.isfinite(intensity[:, 0]).any() and np.isfinite(intensity[:, -1]).any()


# ---- before milestone A: a corrected companion through Append, a same-grid Reintegrate of an extent-frozen map ------

def _refracted_maps(tmp_path, raw, *, mode, request):
    """A refracted qip-qoop map with its refracted q-chi companion, both on automatic grids (frozen on their admitted
    extents)."""
    from dataclasses import replace

    from tests.xdart.scattering.test_gi_refraction_run import _refracting_spec
    intent = _intent(tmp_path, raw, _refracting_spec(), mode=mode)
    intent.processing_mode = "Int 2D"
    intent.gi = replace(intent.gi, mode_2d="qip_qoop")
    intent.bai_2d_args = {**intent.bai_2d_args, "gi_companion_modes_2d": ["q_chi"]}
    executor, identity, events = _run_to_terminal(intent, request_value=request)
    executor.close(identity)
    return intent, [event.kind.name for event in events if event.kind in _TERMINAL], events


def _maps(path, names=("integrated_2d", "integrated_2d/q_chi")):
    from xrd_tools.io.gi_record import read_applied_state
    with h5py.File(path, "r") as handle:
        out = {}
        for name in names:
            group = handle[f"entry/{name}"]
            out[name] = (tuple(int(v) for v in group["frame_index"][()]),
                         tuple(np.asarray(group[axis][()]).tobytes() for axis in ("axis_1", "axis_2")),
                         np.asarray(group["intensity"][()]), read_applied_state(group))
        return out


def _extent_frozen(maps):
    for name, (_labels, _axes, _rows, applied) in maps.items():
        assert applied is not None and applied["refraction"], (name, applied)
        assert applied["range_origin"] and set(applied["range_origin"].values()) == {"admitted_support"}, (name, applied)


def test_l4_a_refracted_companion_appends_on_its_own_extent_frozen_grid(tmp_path):
    """F: a refracted qip-qoop map and its refracted q-chi companion each record the admitted-support origin of their
    automatic grids; an Append of a frame inside both extents (the first frame's image and pose again) joins each on its
    own saved grid, keeps the saved rows bit for bit and reproduces the first row."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    _unused, terminal, events = _refracted_maps(tmp_path, raw, mode="Overwrite", request=171)
    assert terminal == ["FINISHED"], _said_all(events)
    output = sorted((tmp_path / "processed").rglob("scanA*int2d*.nexus"))[0]
    before = _maps(output)
    _extent_frozen(before)
    _frame(raw, "scanA", 2, theta=0.25, energy_kev=10.0)
    (raw / "scanA_0002.tif").write_bytes((raw / "scanA_0000.tif").read_bytes())
    _unused, terminal, events = _refracted_maps(tmp_path, raw, mode="Append", request=172)
    assert terminal == ["FINISHED"], _said_all(events)
    after = _maps(output)
    for name, (labels, axes, rows, applied) in before.items():
        grown_labels, grown_axes, grown_rows, grown_applied = after[name]
        assert grown_labels[:2] == labels and len(grown_labels) == 3, name
        assert grown_axes == axes and grown_applied == applied, name
        np.testing.assert_array_equal(grown_rows[:2], rows, err_msg=name)
        np.testing.assert_allclose(grown_rows[2], rows[0], rtol=1e-6, equal_nan=True, err_msg=name)


def test_l4_a_same_grid_reintegrate_of_an_extent_frozen_map_keeps_its_grid_and_origin(tmp_path, monkeypatch):
    """F: Reintegrate of the refracted qip-qoop map (the same projection) commits on its extent-frozen grid, keeps its
    applied state with the admitted-support origin, and reproduces the rows. (Reintegrate rebuilds the one selected
    mode; the Run-only companion is not part of it, as since 5d3b39e7.)"""
    from pathlib import Path

    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.25, 0.5, 0.3)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent, terminal, events = _refracted_maps(tmp_path, raw, mode="Overwrite", request=173)
    assert terminal == ["FINISHED"], _said_all(events)
    output = sorted((tmp_path / "processed").rglob("scanA*int2d*.nexus"))[0]
    before = _maps(output)
    _extent_frozen(before)
    labels = before["integrated_2d"][0]
    result = run_reintegrate_successor(ReintegrateSuccessorPlan.from_artifact(
        output, entry="entry", dimension="2d", source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(output), expected_labels=labels,
        preparation=ScatteringWorkspace._reintegrate_preparation(intent, "2d")))
    assert result.disposition == "COMMITTED", result
    after = _maps(Path(result.output_artifact), names=("integrated_2d",))
    for name, (labels_a, axes_a, rows_a, applied_a) in after.items():
        labels_b, axes, rows, applied = before[name]
        assert labels_a == labels_b and axes_a == axes and applied_a == applied, name
        np.testing.assert_allclose(rows_a, rows, rtol=1e-6, equal_nan=True, err_msg=name)


def test_l4_reintegrate_freezes_a_new_auto_grid_when_the_q_unit_changes(tmp_path, monkeypatch):
    from dataclasses import replace

    from xrd_tools.reduction import run_reintegrate_successor

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for k, theta in enumerate((0.25, 0.5)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    intent = _intent(tmp_path, raw, _optical(), mode="Overwrite")
    intent.processing_mode = "Int 2D"
    intent.gi = replace(intent.gi, mode_2d="q_chi")
    executor, identity, events = _run_to_terminal(intent, request_value=177)
    executor.close(identity)
    assert [event.kind.name for event in events if event.kind in _TERMINAL] == ["FINISHED"], _said_all(events)
    (output,) = (tmp_path / "processed").rglob("scanA*int2d*.nexus")
    with h5py.File(output, "r") as handle:
        radial = handle["entry/integrated_2d/axis_1"][()]
    intent.bai_2d_args = {**intent.bai_2d_args, "unit": "q_nm^-1"}
    result = run_reintegrate_successor(_reintegrate(output, raw, intent, "2d"))
    assert result.disposition == "COMMITTED", result
    with h5py.File(result.output_artifact, "r") as handle:
        axis = handle["entry/integrated_2d/axis_1"]
        assert axis.attrs["units"] == "qtot_nm^-1"
        np.testing.assert_allclose(axis[()], radial * 10, rtol=2e-7)


def _exit_intent(tmp_path, raw, *, mode):
    from dataclasses import replace
    intent = _intent(tmp_path, raw, _optical(), mode=mode)
    intent.gi = replace(intent.gi, mode_1d="exit_angle")
    intent.bai_1d_args = {key: value for key, value in intent.bai_1d_args.items()
                          if key not in {"radial_range", "azimuth_range"}}
    return intent


def _reintegrate(output, raw, intent, dimension, preparation=None, *, destination_directory=None):
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    from xrd_tools.io.output_transaction import capture_target_snapshot
    from xrd_tools.reduction import ReintegrateSuccessorPlan
    with h5py.File(output, "r") as handle:
        labels = tuple(int(v) for v in handle[f"entry/integrated_{dimension}/frame_index"][()])
    return ReintegrateSuccessorPlan.from_artifact(
        output, entry="entry", dimension=dimension, source_root=str(raw),
        expected_target_snapshot=capture_target_snapshot(output), expected_labels=labels,
        destination_directory=destination_directory,
        preparation=preparation or ScatteringWorkspace._reintegrate_preparation(intent, dimension))


def test_l4_reintegrate_rebinned_auto_grid_covers_the_interior_pose(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    # At 0.28 degrees an extra detector row sits just above the physical horizon.
    for k, theta in enumerate((0.25, 0.28, 0.5)):
        _frame(raw, "scanA", k, theta=theta, energy_kev=10.0)
    terminal, events = _run(tmp_path, raw, mode="Overwrite", request=178)
    assert terminal == ["FINISHED"], _said_all(events)
    (output,) = (tmp_path / "processed").rglob("scanA*.nexus")
    with h5py.File(output, "r") as handle:
        bounds = json.loads(handle["entry/reduction/config/bai_1d_args"][()])["azimuth_range"]
    intent = _exit_intent(tmp_path, raw, mode="Overwrite")
    intent.bai_1d_args = {**intent.bai_1d_args, "npt": 400}
    plan = _reintegrate(output, raw, intent, "1d")
    assert plan.selected_plan["bai_args"]["npt"] == 400
    # Reintegrate's persisted motor column stores the same angle at float32 precision.
    np.testing.assert_allclose(plan.selected_plan["bai_args"]["azimuth_range"], bounds, rtol=1e-7)


def test_l4_a_reintegrated_extent_frozen_output_still_refuses_an_append_beyond_it(tmp_path, monkeypatch):
    """F: Reintegrate of an extent-frozen corrected exit-angle profile keeps its admitted-support origin (the replay
    derives it from the grid it binds; a preparation cannot supply one), its recipe carries it and refuses a malformed
    one, and a later Append beyond the extent still refuses before writing (L4's strict half survives the replay)."""
    import copy
    from pathlib import Path

    import pytest
    from xrd_tools.io.gi_record import read_applied_state
    from xrd_tools.reduction import ReintegrateSuccessorPlan, run_reintegrate_successor
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    raw = tmp_path / "raw"
    raw.mkdir()
    _frame(raw, "scanA", 0, theta=0.25, energy_kev=10.0)
    _frame(raw, "scanA", 1, theta=0.5, energy_kev=10.0)
    assert _run(tmp_path, raw, mode="Overwrite", request=175)[0] == ["FINISHED"]
    output = sorted((tmp_path / "processed").rglob("scanA*.nexus"))[0]
    with h5py.File(output, "r") as handle:
        saved = read_applied_state(handle["entry/integrated_1d"])["range_origin"]
    assert saved and set(saved.values()) == {"admitted_support"}, saved
    intent = _exit_intent(tmp_path, raw, mode="Overwrite")
    plan = _reintegrate(output, raw, intent, "1d")

    def plain(origins):
        return {key: dict(value) for key, value in origins.items()}
    assert plain(plan.selected_plan["gi_range_origins"]) == {"1d": saved}
    recipe = plan.as_recipe()
    assert plain(ReintegrateSuccessorPlan.from_recipe(recipe).selected_plan["gi_range_origins"]) == {"1d": saved}
    forged = copy.deepcopy(recipe)
    text = repr(forged)
    assert text.count("'admitted_support'") == 1, text[:300]

    def forge(node):
        if isinstance(node, dict):
            return {key: ("requested" if value == "admitted_support" else forge(value)) for key, value in node.items()}
        if isinstance(node, list):
            return [forge(value) for value in node]
        return node
    with pytest.raises(ValueError, match="GI range origins are malformed"):
        ReintegrateSuccessorPlan.from_recipe(forge(forged))
    from xdart.gui.tabs.scattering.page import ScatteringWorkspace
    preparation = ScatteringWorkspace._reintegrate_preparation(intent, "1d")
    other = "radial_range" if "radial_range" not in saved else "azimuth_range"
    preparation["selected_plan"]["gi_range_origins"] = {"1d": {other: "admitted_support"}}
    try:
        injected = _reintegrate(output, raw, intent, "1d", preparation)
    except ValueError:
        injected = None  # refused outright
    assert injected is None or plain(injected.selected_plan["gi_range_origins"]) == {"1d": saved}
    result = run_reintegrate_successor(plan)
    assert result.disposition == "COMMITTED", result
    replayed = Path(result.output_artifact)
    with h5py.File(replayed, "r") as handle:
        assert read_applied_state(handle["entry/integrated_1d"])["range_origin"] == saved
    second_destination = tmp_path / "second-replay"
    second_destination.mkdir()
    second_plan = _reintegrate(replayed, raw, intent, "1d", destination_directory=second_destination)
    assert plain(second_plan.selected_plan["gi_range_origins"]) == {"1d": saved}
    second = run_reintegrate_successor(second_plan)
    assert second.disposition == "COMMITTED", second
    with h5py.File(second.output_artifact, "r") as handle:
        assert read_applied_state(handle["entry/integrated_1d"])["range_origin"] == saved
    before = replayed.read_bytes()
    _frame(raw, "scanA", 2, theta=0.1, energy_kev=10.0)
    _terminal, events = _run(tmp_path, raw, mode="Append", request=176)
    said = _said_all(events)
    assert ("The projected detector coverage of the new grazing-incidence frames extends beyond the saved exit_angle "
            "grid. Choose Overwrite to rebuild this output with all frames.") in said, said
    assert replayed.read_bytes() == before
