"""Fit notebook range custody through Int's displayed source and the shared fit host."""
from dataclasses import replace
import json
from threading import Event

import numpy as np
import pytest

import xdart.gui.tabs.scattering.analysis_mount as mount
from tests.xdart.scattering.test_fit_tools_preservation import _close_page, _page, _settle, _show, _trace
from tests.xdart.scattering.test_ranges_from_view_1229 import _notches, _point, _quiet, _type_bounds, _until, qapp
from tests.xdart.test_fit_source_gui import _drain
from xdart.gui.widgets import file_dialogs
from xrd_tools.notebooks import run_recipe


def _phase_pattern(tmp_path):
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter
    from xrd_tools.analysis.phase import PhaseModel

    cif = tmp_path / "synthetic.cif"
    structure = Structure(Lattice.cubic(4.1), ["Cs", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    cif.write_text(str(CifWriter(structure)), encoding="utf-8")
    model = PhaseModel.from_cif(cif)
    model.calculate_peaks(wavelength=1.0)
    q = np.linspace(2.0, 6.0, 1601)
    y = np.full_like(q, 5.0)
    for peak in model.peaks:
        y += float(peak.intensity) * np.exp(-0.5 * ((q - float(peak.q)) / 0.015) ** 2)
    return cif, q, y


def _export_recipe(dialog, monkeypatch, destination, settle):
    monkeypatch.setattr(file_dialogs, "browse", lambda *args, **kwargs: (str(destination),))
    dialog.export_actions.buttons["jupyter"].click()
    settle()
    assert destination.is_file(), dialog.status.text()
    cells = json.loads(destination.read_text(encoding="utf-8"))["cells"]
    settings_cell = next(cell["source"] for cell in cells
                         if cell["cell_type"] == "code" and "recipe = recipe_from_json" in cell["source"])
    namespace = {}
    exec("".join(settings_cell), namespace)
    return namespace["recipe"]


def _assert_replay(recipe, fitted, tmp_path):
    replay = run_recipe(recipe, bundle_root=tmp_path, data_root=tmp_path)
    assert replay.ok, replay.message
    assert replay.result.parameter_names == fitted.parameter_names
    assert replay.result.parameter_values == pytest.approx(fitted.parameter_values, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("kind", ("peak", "phase"))
def test_int_displayed_fit_exports_its_admitted_range(qapp, monkeypatch, tmp_path, kind):
    if kind == "peak":
        axis = np.linspace(1.0, 4.0, 601)
        y = 50 + 10 * axis
        for center in (1.6, 3.3):
            y += 500 * np.exp(-0.5 * ((axis - center) / 0.025) ** 2)
        used, next_range = (1.4, 3.6), (2.7, 3.6)
        range_key = "fit_bounds"
    else:
        cif, axis, y = _phase_pattern(tmp_path)
        used, next_range = (2.25, 5.75), (2.75, 5.5)
        range_key = "fit_range"
        monkeypatch.setattr(mount, "phase_wavelength_angstrom", lambda controller, frame: 1.0)
        monkeypatch.setenv("XDART_PHASE_LIBRARY", str(tmp_path / "phase-library"))

    trace, anchor = _trace(axis, y, unit="q_A^-1")
    page = _page()
    try:
        dialog = _show(page, monkeypatch, kind, trace, anchor)
        if kind == "peak":
            dialog.auto_check.setChecked(False)
            dialog.adv_centers.setText("1.6, 3.3")
            row = dialog.range_row
        else:
            dialog.phase_source.add_cif_paths((str(cif),))
            row = dialog.fit_range_row
        dialog.full_btn.click()
        _type_bounds(row, used)
        assert dialog.vnext_fit_values()[range_key] == used
        dialog.fit_btn.click()
        assert page._consume_analysis_update(_settle(page))
        result = getattr(page, f"_{kind}_result")
        assert result is not None and result.code == "OK", page._notice_text
        rows = dialog.table.rowCount()
        assert rows > 0

        _type_bounds(row, next_range)
        assert dialog.vnext_fit_values()[range_key] == next_range
        assert dialog.table.rowCount() == rows
        recipe = _export_recipe(dialog, monkeypatch, tmp_path / "int.ipynb", qapp.processEvents)
        settings = dict(recipe.settings)
        assert settings[range_key] == used, "The notebook must record the displayed fit's admitted range"
        if kind == "peak":
            assert settings["manual_centers"] == (1.6, 3.3) and settings["n_peaks"] == 2
        else:
            assert settings["fit_range_unit"] == "q_A^-1"
        _assert_replay(recipe, result, tmp_path)
    finally:
        _close_page(page, qapp)


def test_hosted_phase_export_keeps_the_fitted_two_theta_range_and_unit(qapp, monkeypatch, tmp_path):
    from xdart.gui.analysis.snapshot_fit_host import SnapshotFitHost
    from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot
    from xrd_tools.core.containers import convert_radial_axis

    monkeypatch.setenv("XDART_PHASE_LIBRARY", str(tmp_path / "phase-library"))
    cif, q, y = _phase_pattern(tmp_path)
    two_theta = convert_radial_axis(q, "q_A^-1", "2th_deg", 1.0)
    snapshot = FitInputSnapshot(FitInputKey("degrees", "degrees", "0" * 64, 1),
                                (FitAxis("2θ", "2th_deg", two_theta),), y, wavelength_angstrom=1.0)
    host = SnapshotFitHost("phase", current=lambda: snapshot, scope=lambda: snapshot.key)
    try:
        dialog = host.dialog
        dialog.show()
        host.reload()
        _drain(qapp, host)
        dialog.phase_source.add_cif_paths((str(cif),))
        used = (20.0, 54.0)
        dialog.full_btn.click()
        _type_bounds(dialog.fit_range_row, used)
        assert dialog.vnext_fit_values()["fit_range_unit"] == "2th_deg"
        dialog.fit_btn.click()
        _drain(qapp, host)
        fitted = host.shown_outcome
        assert fitted is not None and fitted.ok, dialog.status.text()

        dialog.full_btn.click()
        current = dialog.vnext_fit_values()
        assert (current["fit_range"], current["fit_range_unit"]) == (None, "q_A^-1")
        recipe = _export_recipe(dialog, monkeypatch, tmp_path / "host.ipynb", lambda: _drain(qapp, host))
        settings = dict(recipe.settings)
        assert (settings["fit_range"], settings["fit_range_unit"]) == (used, "2th_deg")
        _assert_replay(recipe, fitted.result, tmp_path)
    finally:
        host.dialog.close()
        _drain(qapp, host)
        host.shutdown()


def test_phase_fit_all_exports_its_admitted_range_after_a_single_fit(qapp, monkeypatch, tmp_path):
    from xdart.gui.analysis.snapshot_fit_host import FitTarget, SnapshotFitHost
    from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot

    monkeypatch.setenv("XDART_PHASE_LIBRARY", str(tmp_path / "phase-library"))
    cif, q, y = _phase_pattern(tmp_path)
    snapshot = FitInputSnapshot(FitInputKey("current", "current", "0" * 64, 1),
                                (FitAxis("q", "q_A^-1", q),), y, wavelength_angstrom=1.0)
    batch_snapshot = replace(snapshot, key=replace(snapshot.key, result_identity="batch frame"))
    host = SnapshotFitHost("phase", current=lambda: snapshot, scope=lambda: snapshot.key,
                           batch=lambda: (FitTarget("batch frame", lambda: batch_snapshot),))
    try:
        dialog = host.dialog
        dialog.resize(1400, 1000)
        dialog.show()
        host.reload()
        _drain(qapp, host)
        dialog.phase_source.add_cif_paths((str(cif),))
        dialog.full_btn.click()
        _type_bounds(dialog.fit_range_row, (2.25, 5.75))
        dialog.fit_btn.click()
        _drain(qapp, host)
        assert host.shown_outcome is not None and host.shown_outcome.ok, dialog.status.text()

        admitted = (2.25, 5.7501)  # a different interval with the same sampled points
        _type_bounds(dialog.fit_range_row, admitted)
        dialog.batch_btn.click()
        _drain(qapp, host)
        assert host.holds_batch and all(outcome.ok for outcome in host.outcomes), dialog.status.text()

        _type_bounds(dialog.fit_range_row, (2.6, 5.4))
        assert dialog.vnext_fit_values()["fit_range"] == (2.6, 5.4)
        recipe = _export_recipe(dialog, monkeypatch, tmp_path / "held.ipynb", lambda: _drain(qapp, host))
        assert dict(recipe.settings)["fit_range"] == admitted
        assert recipe.input.label == "batch frame"
    finally:
        host.dialog.close()
        _drain(qapp, host)
        host.shutdown()


def test_peak_fit_all_locks_follow_view_until_the_run_finishes(qapp):
    from tests.xdart.scattering.test_snapshot_fit_host import sample
    from xdart.gui.analysis.snapshot_fit_host import FitTarget, SnapshotFitHost

    snapshot = sample()
    reached, finish = Event(), Event()

    def read_frame():
        reached.set()
        if not finish.wait(20):
            raise TimeoutError("waiting to release the Fit all input")
        return snapshot

    host = SnapshotFitHost("peak", current=lambda: snapshot, scope=lambda: snapshot.key,
                           batch=lambda: (FitTarget("batch frame", read_frame),))
    try:
        dialog = host.dialog
        dialog.resize(1400, 1000)
        dialog.show()
        host.reload()
        _drain(qapp, host)
        widget = dialog.fit_view.plot
        box = widget.getViewBox()
        assert _until(qapp, lambda: box.sceneBoundingRect().width() > 50)
        assert dialog.full_btn.isChecked()
        dialog.fit_view.follow_view.setChecked(True)
        dialog.batch_btn.click()
        assert reached.wait(10), dialog.status.text()
        before_zoom = tuple(box.viewRange()[0])
        _notches(widget, _point(widget, box), count=3)
        _quiet(qapp)
        assert host.computing and tuple(box.viewRange()[0]) != before_zoom
        assert dialog.full_btn.isChecked()

        finish.set()
        _drain(qapp, host)
        assert host.holds_batch and all(outcome.ok for outcome in host.outcomes), dialog.status.text()
        _notches(widget, _point(widget, box), count=3)
        assert _until(qapp, lambda: not dialog.full_btn.isChecked()), "Follow view resumes when Fit all finishes"
    finally:
        finish.set()
        host.dialog.close()
        _drain(qapp, host)
        host.shutdown()
