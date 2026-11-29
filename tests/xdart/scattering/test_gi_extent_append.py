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
    assert ("New grazing-incidence data extend beyond the saved exit_angle grid. Choose Overwrite to rebuild this "
            "output with all frames.") in said, said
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
