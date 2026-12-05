"""Shared host: real fit worker, before-fit export and held Int capabilities."""
from dataclasses import replace
import json
import time
import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets
from xrd_tools.analysis.fit_snapshot import FitInputKey, FitInputSnapshot, FitAxis
from xdart.gui.analysis.snapshot_fit_host import SnapshotFitHost, FitTarget


def sample(identity='scan', generation=1):
    x = np.linspace(1., 4., 301)
    y = 20 + 500 * np.exp(-.5 * ((x - 2.5) / .03)**2)
    return FitInputSnapshot(FitInputKey(identity, '/data/' + identity + '.nexus', 'admitted', generation),
                            (FitAxis('q', 'q_A^-1', x),), y, wavelength_angstrom=1.)


def drain(app, host):
    deadline = time.monotonic() + 10
    while host.computing and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert not host.computing


def test_before_fit_export_and_single_batch_use_same_real_owner(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    state = [sample()]
    host = SnapshotFitHost('peak', current=lambda: state[0], scope=lambda: state[0].key,
                           batch=lambda: tuple(FitTarget(str(i), lambda i=i: sample(str(i))) for i in range(3)))
    host.dialog.show()
    host.reload()
    drain(app, host)
    assert host.dialog.batch_btn.isEnabled() and not host.dialog.live_check.isEnabled()
    from xdart.gui.widgets import file_dialogs
    offered = []
    def cancel(*args, **kwargs):
        offered.append(kwargs['default_name'])
        return ()
    monkeypatch.setattr(file_dialogs, 'browse', cancel)
    for format in ('jupyter', 'marimo'):
        host.dialog.export_actions.choose(format)
    assert offered == ['scan_peak.ipynb', 'scan_peak.py']
    # Current settings exported even before any fit has succeeded.
    host.column_row.editor.setCurrentText('del')
    host.export_to(tmp_path / 'fit.ipynb')
    assert (tmp_path / 'fit.ipynb').is_file()
    assert len(tuple(tmp_path.glob('fit.ipynb.batch-*.input.npz'))) == 3
    # Both direct and GUI worker exports preserve the selected experimental trend column.
    host._export(tmp_path / 'worker.ipynb')
    drain(app, host)
    for name in ('fit.ipynb', 'worker.ipynb'):
        config = next(cell['source'] for cell in json.loads((tmp_path / name).read_text())['cells']
                      if cell['cell_type'] == 'code' and 'recipe = recipe_from_json' in cell['source'])
        namespace = {}
        exec(config, namespace)
        assert namespace['recipe'].trend_column == 'del'
    host.dialog.fit_btn.click()
    drain(app, host)
    assert host.outcomes, host.dialog.status.text()
    assert host.outcomes[0].ok and abs(host.outcomes[0].params['center_0'] - 2.5) < 1e-7
    host.dialog.batch_btn.click()
    drain(app, host)
    assert len(host.outcomes) == 3 and all(o.ok for o in host.outcomes)
    assert sum(o.result is not None for o in host.outcomes) == 1
    host.export_csv(tmp_path / 'fit.csv')
    assert 'result' in (tmp_path / 'fit.csv').read_text()
    host.dialog.close()
    assert host.snapshot is None and host.dialog._x is None and host.dialog._y is None
    assert not host.dialog.fit_view.projection.upper.series
    while host.shutdown().status.value == 'pending':
        app.processEvents()


def test_replaced_or_changed_scope_cannot_adopt_completed_fit():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    state = [sample()]
    host = SnapshotFitHost('peak', current=lambda: state[0], scope=lambda: state[0].key)
    host.reload()
    drain(app, host)
    host.dialog.fit_btn.click()
    state[0] = replace(state[0], key=replace(state[0].key, generation=2))
    drain(app, host)
    assert not host.outcomes
    host.dialog.close()
    host.shutdown()


def _lineout_receipt(tmp_path, *, second_exists=True, typed=False, first_replaced=False):
    from tests.core.test_fit_sources_1230 import UB, rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _volume, settle
    from xdart.gui.tabs.rsm.fit_windows import RSMLineoutWindow
    from xrd_tools.analysis.fit_sources import rsm_lineout_snapshot
    from xrd_tools.io.analysis_artifact import read_analysis_artifact
    from xrd_tools.notebooks.inputs import SourceReference

    axes = _axes((30, 32, 34))
    data = _volume(axes, (0.6, -0.7, 0.9))
    first = rsm_payload(tmp_path, axes, data, name="first_rsm.nexus", ub=UB)
    first_path = str(tmp_path / "first_rsm.nexus")
    if first_replaced:
        # An already opened result can still supply its recorded UB after the file on disk changes.
        (tmp_path / "first_rsm.nexus").unlink()
        replacement = rsm_payload(tmp_path, axes, data, name="first_rsm.nexus", ub=2 * UB)
        assert replacement.result_fingerprint == first.result_fingerprint
        assert replacement.inspection.request_fingerprint == first.inspection.request_fingerprint
    late = tmp_path / "second_rsm.nexus"
    if second_exists:
        second = rsm_payload(tmp_path, axes, data, name=late.name, ub=UB)
        second_fingerprint = second.result_fingerprint
    else:
        second_fingerprint = None

    def targets(selection):
        chosen = dict(selection)

        def load(path):
            payload = first if first_replaced and path == first_path else read_analysis_artifact(path)
            key = FitInputKey(path, path, payload.result_fingerprint, 1, selection=selection)
            return rsm_lineout_snapshot(payload, key, axis=chosen["axis"], centre=chosen["centre"],
                                        width=chosen["width"])

        reference = (SourceReference(first_path, "rsm_lineout", first_path, first.result_fingerprint,
                                     first.inspection.request_fingerprint, selection[:3], original_path=first_path)
                     if first_replaced else None)
        return (FitTarget(first_path, lambda: load(first_path), reference=reference),
                FitTarget(str(late), lambda: load(str(late))))

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = RSMLineoutWindow()
    window.configure_batch(targets, source_root=tmp_path)
    window.show_result(first.inspection.path, first)
    settle(app, window)
    if typed:
        window.host.column_row.editor.setCurrentText("Typed values")
        window.host.set_typed_values("Temperature (K)", {first.inspection.path: 108, str(late): 140})
    window.fit_dialog.auto_check.setChecked(False)
    window.fit_dialog.model_combo.setCurrentIndex(0)
    window.fit_dialog.batch_btn.click()
    settle(app, window)
    return app, window, late, axes, data, second_fingerprint


def test_held_export_completes_even_when_the_live_lineout_is_invalid(tmp_path, monkeypatch):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle
    from xdart.gui.widgets import file_dialogs

    app, window, _late, _axes, _data, _fingerprint = _lineout_receipt(tmp_path)
    try:
        assert [outcome.ok for outcome in window.host.outcomes] == [True, True]
        width = window.rows["width_k"].editor
        width.setText("-1")
        width.editingFinished.emit()
        settle(app, window)
        assert window.host.holds_batch
        with pytest.raises(ValueError, match="FIT_LINEOUT_INVALID"):
            window.selection()

        destination = tmp_path / "held.ipynb"
        monkeypatch.setattr(file_dialogs, "browse", lambda *args, **kwargs: (str(destination),))
        window.fit_dialog.export_actions.buttons["jupyter"].click()
        settle(app, window)
        assert destination.is_file()
        assert window.fit_dialog.status.text() == f"Exported {destination}"
    finally:
        close(app, window)


@pytest.mark.parametrize("second_exists", [False, True], ids=["missing", "changed-metric"])
def test_held_export_does_not_rebind_an_unopened_result(tmp_path, second_exists):
    from tests.core.test_fit_sources_1230 import UB, rsm_payload
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close

    app, window, late, axes, data, original = _lineout_receipt(tmp_path, second_exists=second_exists)
    try:
        assert [outcome.ok for outcome in window.host.outcomes] == [True, second_exists]
        if second_exists:
            late.unlink()
        replacement = rsm_payload(tmp_path, axes, data, name=late.name, ub=2 * UB)
        if second_exists:
            assert replacement.result_fingerprint == original  # the fitted reciprocal metric nevertheless differs

        destination = tmp_path / "held.ipynb"
        with pytest.raises(ValueError, match=r"INPUT_(CHANGED|UNBOUND): .*second_rsm"):
            window.host.export_to(destination)
        assert not destination.exists()
    finally:
        close(app, window)


def test_held_csv_keeps_the_run_coordinate_units_after_an_invalid_edit(tmp_path):
    import csv
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close, settle

    app, window, _late, _axes, _data, _fingerprint = _lineout_receipt(tmp_path)
    try:
        assert all(outcome.ok for outcome in window.host.outcomes)
        destination = tmp_path / "held.csv"
        window.host.export_csv(destination)
        held = destination.read_bytes()
        width = window.rows["width_k"].editor
        width.setText("-1")
        width.editingFinished.emit()
        settle(app, window)
        assert window.host.holds_batch and window.host.snapshot is None

        window.host.export_csv(destination)
        assert destination.read_bytes() == held
        rows = list(csv.DictReader(held.decode("utf-8").splitlines()))
        assert {tuple(map(tuple, json.loads(row["coordinate_units"]))) for row in rows} == {(("h", "r.l.u."),)}
    finally:
        close(app, window)


def test_held_csv_keeps_a_failed_targets_admitted_typed_value(tmp_path):
    import csv
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close

    app, window, late, _axes, _data, _fingerprint = _lineout_receipt(tmp_path, second_exists=False, typed=True)
    try:
        assert [outcome.ok for outcome in window.host.outcomes] == [True, False]
        destination = tmp_path / "failed.csv"
        window.host.export_csv(destination)
        rows = list(csv.DictReader(destination.read_text("utf-8").splitlines()))
        failed = [row for row in rows if row["status"] == "failed"]
        assert [(row["input"], row["x"], row["x_label"]) for row in failed] == [
            (str(late), "140.0", "Temperature (K)")]
    finally:
        close(app, window)


def test_held_source_reference_replay_refuses_a_replaced_resident_metric(tmp_path):
    from tests.xdart.scattering.test_rsm_fit_windows_1230 import close

    app, window, _late, _axes, _data, _fingerprint = _lineout_receipt(tmp_path, first_replaced=True)
    try:
        assert [outcome.ok for outcome in window.host.outcomes] == [True, True]
        assert window.host.outcomes[0].params["xi_0"] > 0
        destination = tmp_path / "held_metric.ipynb"
        window.host.export_to(destination)
        config = json.loads(destination.read_text("utf-8"))["cells"][1]["source"]
        namespace = {}
        exec(config, namespace)
        recipe = namespace["recipe"]
        assert recipe.input.label.endswith("second_rsm.nexus")  # check the non-primary source reference too
        replayed = namespace["run_recipe_batch"](recipe, bundle_root=namespace["BUNDLE_ROOT"],
                                                  data_root=namespace["DATA_ROOT"])
        assert [item.ok for item in replayed] == [False, True]
        assert "INPUT_CHANGED:" in replayed[0].message and "reciprocal metric" in replayed[0].message
    finally:
        close(app, window)
