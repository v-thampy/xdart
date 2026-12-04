"""Real worker, numerical owner and artifact round trips for the native page."""

from dataclasses import replace
import json
import re
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import PageCleanup
from xdart.gui.tabs.stitch.page import StitchPage
from xdart.gui.tools.stitch_values import (
    StitchFrameSelector, StitchSourceSelection, StitchToolForm, prepare_stitch_tool,
)
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.stitch_operation import (
    StitchGeometryKind, StitchOperationExecution, run_stitch_operation,
)
from xrd_tools.analysis.xu_stitch_calibration import canonical_surface_resource_bytes
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact
from xrd_tools.integrate.stitch_conditioning import StitchConditioning
from xdart.gui.widgets.scientific_plot import scaled_intensity
from tests.core.test_stitch_operation import _form, _goniometer_record, _ring


class _Status:
    def show(self, text, timeout_ms=0):
        pass


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _wait(page, qapp, timeout=30, *, catalog=False):
    until = time.monotonic() + timeout
    qapp.processEvents()
    while True:
        # a shown result the page dropped from memory is reloaded between its other work (C12)
        # a Run's or Preview's outputs are planned, then each checked (and run) at its turn (SKIP-REFUSED-SCANS-1224)
        while (page._owner.busy or page._source_observer.computing or page._raw_pending or page._queued_jobs
               or getattr(page, "_planning", None) is not None or getattr(page, "_job_output", None) is not None
               or getattr(page, "_reload_pending", None)
               or (catalog and page._result_browser.busy)) and time.monotonic() < until:
            qapp.processEvents()
            time.sleep(.005)
        qapp.processEvents()
        # The browser's 1.5 s idle poll can start a new folder read in that last pump (main CI run 45963782174):
        # the catalog has landed only once the browser is idle right after a pump.
        if not (catalog and page._result_browser.busy) or time.monotonic() >= until:
            break
    assert not page._owner.busy, page.run_bar.readinessLabel.full_text()
    if catalog:
        assert not page._result_browser.busy


def _dispose(page, qapp, timeout=30):
    """Shut the page down, wait for its workers, then delete it: a page left alive keeps its widgets in the
    process, and every later theme or font change restyles them (QT-TEST-LIFECYCLE). Shutdown stays pending while
    the result browser closes (hosted run 40636668726), so it is retried until clean."""
    until = time.monotonic() + timeout
    receipt = page.shutdown()
    while receipt.status is PageCleanup.PENDING and time.monotonic() < until:
        qapp.processEvents()
        time.sleep(.005)
        receipt = page.shutdown()
    assert receipt.status is PageCleanup.CLEAN, receipt
    page.deleteLater()




def _as_native(form, scans="1"):
    """The same synthetic source as a native one-scan Spec selection."""
    return replace(form, source_selection=StitchSourceSelection(
        "Spec", (str(form.spec_path),), scans=scans, image_dir=str(form.image_dir),
        image_stem=form.image_stem), q_range=None, conditioning=StitchConditioning("auto"))


def _fill_native(page, form):
    page.load_form(_as_native(form))
    page.set_field("output_path", str(Path(form.output_path).parent))
    page.set_sources((form.spec_path,))
    page.set_field("radial_auto", True)
    page.set_field("threshold", "")


def test_native_preview_displays_conditional_affine_warning_and_keeps_run_available(qapp, tmp_path):
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = _native_form(tmp_path, "multigeometry", scans="1")
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        page.preview_button.click()
        _wait(page, qapp)
        assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
        assert page._owner.prepared.warnings
        text = page.preview_text.toPlainText()
        assert "Warnings" in text
        assert "If del is mounted on nu" in text
        assert "stacked calibration" in text
        assert not list(Path(form.output_path).parent.glob("*.nexus"))
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_stitch_grouping_question_cannot_apply_to_a_superseded_source(qapp, tmp_path):
    from xdart.gui.tabs.scattering.point_images_editor import PointImagesDialog
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = _native_form(tmp_path, "multigeometry", scans="1")
    selection = form.source_selection
    source = Path(selection.paths[0])
    replacement = source.with_name("other")
    replacement.write_text(source.read_text(), encoding="utf-8")
    files = sorted(Path(selection.image_dir).glob("sample_scan1_*.raw"))
    for index, path in enumerate(files):
        grouped = path.with_name(f"{path.stem.rsplit('_', 1)[0]}_{len(files) + index:04d}.raw")
        grouped.write_bytes(path.read_bytes())
    page = StitchPage(empty_host_services(_Status()))
    seen = []
    timer = QtCore.QTimer()

    def replace_source():
        dialog = qapp.activeModalWidget()
        if not isinstance(dialog, PointImagesDialog) or dialog in seen:
            return
        seen.append(dialog)
        if len(seen) == 1:
            page.set_sources((replacement,))
            dialog.remember_file.editor.setChecked(True)
            dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
        else:
            dialog.reject()

    timer.timeout.connect(replace_source)
    timer.start(5)
    page.show()
    try:
        page.load_form(form)
        page.set_sources((source,))
        _wait(page, qapp)
        assert len(seen) == 1
        assert page.point_images.document() == {"choices": []}
    finally:
        timer.stop()
        _dispose(page, qapp)


@pytest.mark.parametrize("grouped", [False, True])
def test_metadata_shows_experimental_columns_and_separate_provenance(qapp, tmp_path, grouped):
    from xdart.gui.tabs.scattering.analysis_mount import MetadataResultDialog
    form = _form(tmp_path, "multigeometry")
    spec = Path(form.spec_path)
    content = spec.read_text().replace("17000.018", "12398.41984")
    content = content.replace("#N 3", "#N 4").replace("#L del  nu  energy", "#L del  nu  energy  diode")
    content = content.replace("14 -10 12398.41984\n", "14 -10 12398.41984 123\n")
    content = content.replace("15 -10 12398.41984\n", "15 -10 12398.41984 456\n")
    if grouped:
        content += "\n" + content[content.index("#S 1"):].replace("#S 1", "#S 2").replace(" 123\n", " 789\n")
        for index in range(2):
            image = Path(form.image_dir) / f"sample_scan1_{index:04d}.raw"
            image.with_name(f"sample_scan2_{index:04d}.raw").write_bytes(image.read_bytes())
    spec.write_text(content)
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        if grouped:
            page.set_field("image_stem", "sample_scan{scan}_")
            page.set_field("scan", "[1,2]")
            page.set_field("output_family", "combined")
        page.begin_preview(); _wait(page, qapp)
        assert page._owner.prepared is not None, page.run_bar.readinessLabel.full_text()
        page.run_bar.startButton.click(); _wait(page, qapp)
        assert page._current_payload() is not None
        page.metadata_button.click(); _wait(page, qapp)
        dialog = page._metadata_dialog
        assert isinstance(dialog, MetadataResultDialog)
        assert dialog.source_selector.count() == (2 if grouped else 1)
        headers = [dialog.table.horizontalHeaderItem(col).text() for col in range(dialog.table.columnCount())]
        diode = headers.index("diode")
        assert dialog.table.rowCount() == 2
        assert float(dialog.table.item(0, diode).text()) == 123
        assert dialog.table.verticalHeaderItem(0).text() == ("1-0" if grouped else "0")
        if grouped:
            dialog.source_selector.setCurrentIndex(1)
            assert float(dialog.table.item(0, diode).text()) == 789
            assert dialog.table.verticalHeaderItem(0).text() == "2-0"
        dialog.provenance_button.click()
        assert json.loads(dialog.provenance_text.toPlainText()) == json.loads(page._current_payload().provenance_json)
        assert dialog.provenance_text.isReadOnly()
        dialog.close()
        # Reopening does not pass stale cached metadata off as saved experimental data.
        spec.write_text(content + "\n#C changed since stitching\n")
        page.metadata_button.click(); _wait(page, qapp)
        assert page._metadata_dialog.table.rowCount() == 0
        assert "changed" in page._metadata_dialog.status.text().lower()
        assert page._metadata_dialog.provenance_button.isEnabled()
    finally:
        _dispose(page, qapp)


def test_native_source_controls_ranges_and_threshold_semantics(qapp, tmp_path):
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, _form(tmp_path, "multigeometry"))
        assert page.build_form().q_range is None
        assert page.build_form().conditioning.mode == "auto"
        assert not page.radial_range._toggle[1].isChecked()
        page.radial_range._toggle[1].click()
        assert page.build_form().q_range is not None
        page.set_field("unit", "2θ (°)")
        assert page.build_form().unit == "2th_deg"
        assert page.radial_range.label.text() == "2θ (°)"
        page.set_field("threshold", "125")
        page.set_field("threshold_min", "4")
        policy = page.build_form().conditioning
        assert (policy.mode, policy.threshold_min, policy.threshold_max) == ("manual", 4., 125.)
        page.threshold_range._toggle[1].click()
        assert page.build_form().conditioning.mode == "off"
        page.threshold_range._toggle[1].click()
        assert page.build_form().conditioning.mode == "manual"
        page.set_field("threshold", "")
        assert page.build_form().conditioning.mode == "auto"
        assert page._value("threshold_min") == 0.
        page.set_field("scan", "1,2,[2-5,8]")
        assert page.build_form().source_selection.scans == "1,2,[2-5,8]"
        page.set_field("output_family", "combined")
        assert page.build_form().output_family == "combined"
        page.set_field("output_family", ";;combined")
        assert page.build_form().output_families == ("", "", "combined")
        assert page.build_form().output_family is None
        restored = page.build_form()
        page.load_form(restored)
        assert page.build_form().fingerprint == restored.fingerprint
        page.set_field("scan_mode", "Stitch All")
        assert page.build_form().source_selection.stitch_all
        assert page._rows["scan"].isHidden()
        page.set_field("source_kind", "NeXus")
        files = (str(tmp_path / "one.nxs"), str(tmp_path / "two.nxs"))
        page.set_sources(files)
        assert page.build_form().source_selection.paths == files
        assert page._rows["image_dir"].isHidden()
        page.set_field("source_kind", "Directory")
        page.set_sources((str(tmp_path),))
        assert page.build_form().source_selection.kind == "Directory"
        assert page._rows["scan_mode"].isHidden()
    finally:
        _dispose(page, qapp)


def test_grouped_metadata_plot_uses_only_displayed_contributors(qapp, tmp_path):
    from xdart.gui.analysis.scan_plot_dialog import ScanPlotDialog
    form = replace(_form(tmp_path, "multigeometry"),
                   frame_selector=StitchFrameSelector(0, 1))
    spec = Path(form.spec_path)
    content = spec.read_text().replace("17000.018", "12398.41984")
    content = content.replace("del 14 15 1", "del 14 16 2")
    content = content.replace("#N 3", "#N 4").replace("#L del  nu  energy", "#L del  nu  energy  diode")
    content = content.replace("14 -10 12398.41984\n", "14 -10 12398.41984 123\n")
    content = content.replace("15 -10 12398.41984\n", "15 -10 12398.41984 456\n")
    content += "16 -10 12398.41984 999\n"
    second = content[content.index("#S 1"):].replace("#S 1", "#S 2").replace(" 123\n", " 789\n")
    spec.write_text(content + "\n" + second)
    images = Path(form.image_dir)
    (images / "sample_scan1_0002.raw").write_bytes((images / "sample_scan1_0001.raw").read_bytes())
    for index in range(3):
        image = images / f"sample_scan1_{index:04d}.raw"
        image.with_name(f"sample_scan2_{index:04d}.raw").write_bytes(image.read_bytes())
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("image_stem", "sample_scan{scan}_")
        page.set_field("scan", "[1,2]")
        page.set_field("output_family", "combined")
        page.begin_preview(); _wait(page, qapp)
        page.run_bar.startButton.click(); _wait(page, qapp)
        assert page._current_payload() is not None
        page.metadata_button.click()
        popup = page._metadata_dialog
        assert not popup.plot_button.isEnabled()
        _wait(page, qapp)
        assert popup.table.rowCount() == 2
        popup.plot_button.click()
        plot = page._metadata_plot_dialog
        assert isinstance(plot, ScanPlotDialog) and plot.parentWidget() is page
        np.testing.assert_array_equal(plot._table["diode"], [123, 456])
        popup.source_selector.setCurrentIndex(1)
        popup.plot_button.click()
        assert page._metadata_plot_dialog is plot
        np.testing.assert_array_equal(plot._table["diode"], [789, 456])
        plot._write_csv(tmp_path / "metadata.csv")
        import csv
        with (tmp_path / "metadata.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [float(row["diode"]) for row in rows] == [789, 456]
        popup.close(); qapp.processEvents()
        assert plot.isVisible()
        plot.norm_combo.setCurrentText("diode")
        assert plot.isVisible() and len(plot._table["diode"]) == 2
        spec.write_text(content + "\n" + second + "\n#C changed\n")
        page.metadata_button.click(); _wait(page, qapp)
        assert not page._metadata_dialog.plot_button.isEnabled()
        assert "changed" in page._metadata_dialog.status.text().lower()
        page.shutdown(); qapp.processEvents()
        assert page._metadata_plot_dialog is None
    finally:
        _dispose(page, qapp)


def _commit_source_box(page, qapp, text, *, key="Tab"):
    """Edit the source box as a user does: select all, type (or Backspace), commit with Tab/Return."""
    from PySide6.QtTest import QTest
    from pyqtgraph.Qt import QtCore
    editor = page._rows["spec_path"].editor
    editor.setFocus()
    qapp.processEvents()
    editor.selectAll()
    if text:
        QTest.keyClicks(editor, text)
    elif text == "":
        QTest.keyClick(editor, QtCore.Qt.Key.Key_Backspace)
    QTest.keyClick(editor, getattr(QtCore.Qt.Key, f"Key_{key}"))
    qapp.processEvents()


def test_clearing_the_source_box_clears_the_selection_and_refuses_run(qapp, tmp_path):
    """Codex R19-F1: an emptied source box kept the previous source, which Run, Preview and the
    saved settings still used, with Run ready. Clearing it empties the selection (SPEC, NeXus,
    Directory), drops a prepared plan and the tooltip; a typed path is the selection at once."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    page = StitchPage(empty_host_services(_Status()))
    page.show()
    try:
        page.load_form(_native_form(tmp_path, "multigeometry", scans="1"))
        page.preview_button.click()
        _wait(page, qapp)
        assert page._prepared_revision == page._revision and page.run_bar.startButton.isEnabled()
        page.preview_dialog.close()
        page.activateWindow()
        spec, row = page._source_paths, page._rows["spec_path"]
        _commit_source_box(page, qapp, "")
        assert row.current_value() == "" and row.editor.text() == ""
        assert page._source_paths == () and "Spec" not in page.settings()["sources"]
        assert page._prepared_revision is None and not page._queued_jobs
        assert not page.run_bar.startButton.isEnabled()
        assert page.run_bar.readinessLabel.full_text() == "Needs SPEC files"
        assert all(not widget.toolTip() for widget in (row, row.editor, row.label))
        page.preview_button.click()  # nothing is checked without a source
        assert "source path" in page.run_bar.readinessLabel.full_text() and not page._owner.busy
        # a typed path is the selection, and the readiness line follows it at once
        _commit_source_box(page, qapp, spec[0], key="Return")
        _wait(page, qapp)
        assert page._source_paths == spec and page.settings()["sources"]["Spec"] == list(spec)
        assert page.run_bar.readinessLabel.full_text() == (
            "sample, scan 1 · 2 frames · pyFAI MultiGeometry"
            " · Calibration does not record a camera; the local camera is unverified.")
        assert page.run_bar.startButton.isEnabled() and row.toolTip() == spec[0]
        for kind, paths in (("NeXus", (str(tmp_path / "one.nxs"), str(tmp_path / "two.nxs"))),
                            ("Directory", (str(tmp_path),))):
            page.set_field("source_kind", kind)
            page.set_sources(paths)
            _commit_source_box(page, qapp, None, key="Return")  # its own display is not a path
            assert page.build_form().source_selection.paths == paths
            _commit_source_box(page, qapp, "")
            assert page._source_paths == () and kind not in page.settings()["sources"]
            with pytest.raises(ValueError, match="source path"):
                page.build_form()
            assert not page.run_bar.startButton.isEnabled()
    finally:
        _dispose(page, qapp)


def test_run_right_after_typing_in_a_field_checks_and_runs(qapp, tmp_path):
    """Live: typing a scan into Selection and clicking Run (on macOS the click leaves the focus in
    the field) came back "Inputs changed while checking · Run again": disabling the controls for
    the check committed the typing mid-check. The typing now commits before the check starts."""
    from PySide6.QtTest import QTest
    from tests.xdart.tools.test_stitch_native_values import _native_form
    page = StitchPage(empty_host_services(_Status()))
    page.show()
    try:
        page.load_form(_native_form(tmp_path, "multigeometry", scans="1"))
        page.run_bar.writeModeButton.click()  # Replace: the same inputs stitch again (Append skips them)
        # Run waits while the page checks the scan's detector images (since 71bb665a), as a person sees
        # "Checking detector images…" first (ST-TERMINAL: a click during that check did nothing)
        _wait(page, qapp)
        assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
        page.activateWindow()
        page.run_bar.startButton.click()
        _wait(page, qapp)
        assert page.run_bar.readinessLabel.full_text().startswith("Complete"), page.run_bar.readinessLabel.full_text()
        editor = page._rows["scan"].editor
        editor.setFocus()
        qapp.processEvents()
        editor.selectAll()
        QTest.keyClicks(editor, "1")  # typed, not committed: no Return or Tab
        assert editor.hasFocus()
        page.run_bar.startButton.click()  # a click that leaves the focus in the field
        _wait(page, qapp)
        assert page.run_bar.readinessLabel.full_text().startswith("Complete"), page.run_bar.readinessLabel.full_text()
        assert page.build_form().source_selection.scans == "1"
    finally:
        _dispose(page, qapp)


@pytest.mark.parametrize("dtype", ("int32", "uint32"))
def test_native_minimum_only_threshold_edit_excludes_native_ceiling(qapp, tmp_path, dtype):
    from tests.xdart.tools.test_stitch_native_values import _native_form
    from xrd_tools.integrate.stitch_conditioning import condition_stitch_frame
    form = replace(_native_form(tmp_path, "multigeometry", scans="1"), raw_dtype=dtype)
    for path in Path(form.image_dir).glob("*.raw"):
        np.fromfile(path, dtype=np.int32).astype(dtype).tofile(path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        page.begin_preview()
        _wait(page, qapp)
        assert page._owner.prepared is not None, page.run_bar.readinessLabel.full_text()
        ceiling = np.iinfo(dtype).max
        # Decision 39: the PILATUS calibration's counter limit is Auto's ceiling, shown as a hint only
        assert page._value("threshold") is None
        assert page.threshold_range._high.placeholderText() == "Auto · 1048575 (saturation)"
        page.set_field("threshold_min", "4")
        policy = page.build_form().conditioning
        assert policy == StitchConditioning("manual", 4.0, 1048574.0)  # Auto's kept values, from 4
        raw = np.array([[3, 4, 1048574, 1048575, ceiling - 1, ceiling]], dtype=dtype)
        original = raw.copy()
        actual = condition_stitch_frame(raw, policy)
        np.testing.assert_array_equal(np.isfinite(actual), [[False, True, True, False, False, False]])
        np.testing.assert_array_equal(raw, original)
    finally:
        _dispose(page, qapp)


def test_native_saved_frame_popup_keeps_curve_and_shows_thumbnail_fallback(qapp, tmp_path):
    from tests.core.test_analysis_stitch_auxiliary import _publish
    path, raw, project, _receipt = _publish(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(path)
        _wait(page, qapp)
        assert [page.frames.item(i).text() for i in range(page.frames.count())] == ["Full", "2-0", "2-1", "3-0"]
        original_y = page.curve.listDataItems()[0].yData.copy()
        page.scientific.plot_axis.setCurrentIndex(page.scientific.plot_axis.findData("2theta"))
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, original_y)
        assert page.curve.getPlotItem().getAxis("bottom").labelText == "2θ"
        page._show_raw()
        _wait(page, qapp)
        assert page._raw_frame_view.thumbnail is not None
        page.scientific.raw_popup_full.click()
        _wait(page, qapp)
        np.testing.assert_array_equal(page._raw_frame_view.raw, raw)
        page.frames.setCurrentRow(3)
        assert page.scientific.raw_popup_image.canvas.raw_image.size == 0
        assert page.scientific.raw_popup_status.text() == "Loading selected frame…"
        _wait(page, qapp)
        assert "3-0" in page.scientific.raw_popup_status.text()
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, original_y)
        project.rename(tmp_path / "unavailable")
        page.frames.setCurrentRow(2)
        _wait(page, qapp)
        assert page._raw_frame_view.raw is None
        assert "Thumbnail · raw source unavailable" in page.scientific.raw_popup_status.text()
        page.scientific.raw_popup_dialog.close()
        assert page._raw_frame_view is None
        assert page.scientific.raw_popup_image.canvas.raw_image.size == 0
    finally:
        _dispose(page, qapp)


def _stitched_variants(tmp_path):
    """Four Stitch 1D results of the fixture's scan: a; b and d with other polarization factors (a's grid);
    c with 80 points (another grid). Returns their paths and payloads."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = _native_form(tmp_path, "multigeometry", scans="1")
    paths, payloads = [], []
    for name, options in (("a", {}), ("b", {"polarization_factor": .5}), ("c", {"npt_1d": 80}),
                          ("d", {"polarization_factor": .7})):
        prepared = prepare_stitch_tool(replace(form, output_family=name, **options))
        assert prepared.request is not None, prepared
        request = prepared.request
        result = run_stitch_operation(request)
        assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
        paths.append(Path(request.module.output.target))  # All in form's one output folder, names still sealed.
        payloads.append(result.payload)
    return paths, payloads


def test_set_bg_subtracts_the_selected_results_mean_from_every_result_shown_until_cleared(qapp, tmp_path):
    """Maintainer, 2026-09-30: Int's plot-only Set BG in Stitch ("would the plot only -set as background like in
    Int work here easily?" -- "Yes"): the selected results' mean subtracted from each shown; Clear BG drops it.
    Since 1.2.18 another selection keeps it (LIVE-1218-VIEWER2D-BG; his words: "the whole idea is to apply it
    across frames", "In fact this should work in all modes, int 1d, stitch, RSM"): every result shown after it is
    drawn minus it, one on another grid minus it taken at its axis; the records are untouched."""
    paths, payloads = _stitched_variants(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        for path in paths:
            page.open_result(path)
            _wait(page, qapp, catalog=True)
        view, button = page.scientific, page.scientific.background
        view.plot_mode.setCurrentText("Overlay")
        page.browser.set_current_result(str(paths[0]), keep_selection=False)
        page.browser.set_current_result(str(paths[1]), keep_selection=True)  # a and b
        _wait(page, qapp, catalog=True)
        assert not button.isHidden() and button.text() == "Set 1D BG"
        assert set(page.browser.selected_results()) == {str(path) for path in paths[:2]}, (page.browser.listed_results(), page.browser.current_result(), page.browser.selected_results())
        assert len(page._selected()) == 2, (tuple(page._payloads), page.browser.current_result(), page.browser.selected_results())
        raw = [np.asarray(payload.intensity, dtype=np.float64) for payload in payloads[:2]]
        first = lambda: np.asarray(page.curve.listDataItems()[0].yData, dtype=np.float64)  # noqa: E731 (Overlay
        # stacks the others with an offset)
        button.click()
        assert button.text() == "Clear 1D BG", (page.run_bar.readinessLabel.full_text(), page._mode, page.browser.current_result(), [(path, type(page._display_payload(path, payload).view.intensity_1d).__name__, type(page._display_payload(path, payload).view.axis_1d.values).__name__) for path, payload in page._selected()])
        domain, rows, _key = page._background.projection()  # what the view is given
        mean = (raw[0] + raw[1]) / 2
        assert domain == "integrated_1d" and len(rows) == 2
        subtracted = sorted((values for _frame, values in rows), key=lambda values: values[0])
        for values, expected in zip(subtracted, sorted((row - mean for row in raw), key=lambda row: row[0])):
            np.testing.assert_allclose(values, expected, rtol=0, atol=1e-9 * np.abs(mean).max())
        assert any(np.array_equal(first(), values) for values in subtracted)  # and shows them
        button.click()  # Clear BG
        assert button.text() == "Set 1D BG" and page._background.projection() is None
        assert any(np.array_equal(first(), row) for row in raw)
        button.click()
        assert button.text() == "Clear 1D BG"
        key = page._background.active_key
        native = {path: page._display_payload(path, payload).view for path, payload in zip(map(str, paths), payloads)}
        axis_ab = native[str(paths[0])].axis_1d.values
        for path in (paths[3], paths[2], paths[0]):  # d (a's grid), c (80 points: another grid), a again
            page.browser.set_current_result(str(path), keep_selection=False)  # another selection keeps it
            for _tick in range(3):
                _wait(page, qapp, catalog=True)
            assert button.text() == "Clear 1D BG" and page._background.active_key == key
            view_ = native[str(path)]
            expected = view_.intensity_1d - np.interp(view_.axis_1d.values, axis_ab, mean, left=np.nan, right=np.nan)
            np.testing.assert_allclose(first(), expected, rtol=0, atol=1e-9 * np.abs(mean).max(), equal_nan=True)
        axis = view.plot_axis  # 2θ: the same patterns on their own bins, still minus the background
        axis.setCurrentIndex(axis.findData("2theta"))
        _wait(page, qapp, catalog=True)
        assert axis.currentData() == "2theta" and page._background.active_key == key
        np.testing.assert_allclose(first(), native[str(paths[0])].intensity_1d - mean, rtol=0,
                                   atol=1e-9 * np.abs(mean).max(), equal_nan=True)
        stored = read_analysis_artifact(paths[0], expected_kind=AnalysisArtifactKind.STITCH_1D)
        np.testing.assert_array_equal(stored.intensity, payloads[0].intensity)  # display only
    finally:
        _dispose(page, qapp)


def test_average_sum_and_waterfall_show_the_selected_results_as_ints(qapp, tmp_path):
    """Maintainer, 2026-09-30: Average/Sum/Waterfall in Stitch ("this should be straighforward"): Int's view
    modes on the selected results. Average and Sum fold results on one grid; on several they say so (Int's
    view then shows the first), while Waterfall takes each on the first's axis from the fourth result on, as
    Int's."""
    paths, payloads = _stitched_variants(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        for path in paths:
            page.open_result(path)
            _wait(page, qapp, catalog=True)
        view = page.scientific
        view.plot_mode.setCurrentText("Overlay")
        page.browser.set_current_result(str(paths[0]), keep_selection=False)
        page.browser.set_current_result(str(paths[1]), keep_selection=True)  # a and b: one grid
        _wait(page, qapp, catalog=True)
        assert set(page.browser.selected_results()) == {str(path) for path in paths[:2]}, (page.browser.listed_results(), page.browser.current_result(), page.browser.selected_results())
        first, second = payloads[0].intensity, payloads[1].intensity
        assert not np.array_equal(first, second)  # b's polarization factor changed it
        view.plot_mode.setCurrentText("Average")
        _wait(page, qapp, catalog=True)
        (curve,) = page.curve.listDataItems()
        both = np.stack([first, second]).astype(np.float64)  # the record's float32, folded as the view does
        np.testing.assert_allclose(curve.yData, np.nanmean(both, axis=0), rtol=1e-6)
        view.plot_mode.setCurrentText("Sum")
        _wait(page, qapp, catalog=True)
        (curve,) = page.curve.listDataItems()
        np.testing.assert_allclose(curve.yData, np.nansum(both, axis=0), rtol=1e-6)
        assert "one grid" not in view.status.text()
        view.plot_mode.setCurrentText("Overlay")  # Shared browser accumulates visits in Overlay.
        for path in paths[2:]:  # c (80 points) and d
            page.browser.set_current_result(str(path), keep_selection=True)
        assert set(page.browser.selected_results()) == set(map(str, paths))
        view.plot_mode.setCurrentText("Waterfall")
        _wait(page, qapp, catalog=True)
        assert view.bottom_stack.currentWidget() is view.waterfall
        # Maintainer, 2026-09-30: "can this be changed and made more flexible, at least for sum? This is only
        # for display" -- "bin them together on a common grid": on one grid spanning them, each interpolated
        curves = [(np.asarray(payload.axes[0][1], dtype=float), np.asarray(payload.intensity, dtype=float))
                  for payload in payloads]
        for mode in ("Average", "Sum"):
            view.plot_mode.setCurrentText(mode)
            _wait(page, qapp, catalog=True)
            (curve,) = page.curve.listDataItems()
            x = np.asarray(curve.xData, dtype=float)
            assert x.size == max(radial.size for radial, _values in curves)  # as fine as the finest
            rows = np.stack([np.interp(x, radial, values, left=np.nan, right=np.nan) for radial, values in curves])
            expected = np.nanmean(rows, axis=0) if mode == "Average" else np.nansum(rows, axis=0)
            np.testing.assert_allclose(curve.yData, expected, rtol=1e-6)
            assert "one axis" not in view.status.text()
    finally:
        _dispose(page, qapp)


def test_frame_progress_text_reports_the_frame_count_and_named_stage():
    from xdart.gui.tabs.stitch.page import _progress_text

    assert _progress_text("science", 2, 6) == "Stitching · frame 1 of 2"
    assert _progress_text("science", 3, 6) == "Stitching · frame 2 of 2"
    assert _progress_text("projection", 4, 6) == "Building the result…"
    # HOT-PIXEL-MASK-1229: the mask pass reads only each scan's first Unchanged frames, so it names no frame count
    assert _progress_text("hot-pixels", 3, 6) == "Masking hot pixels…"


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_native_preview_run_repeat_reopen_and_overlay_use_real_owners(qapp, tmp_path, backend):
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = _native_form(tmp_path, backend, scans="1")
    prepared = prepare_stitch_tool(replace(form, output_family="reference"))
    assert prepared.request is not None, prepared
    reference_request = prepared.request
    reference = run_stitch_operation(reference_request)
    assert reference.terminal.disposition is ModuleDisposition.COMMITTED
    reference_path = Path(reference_request.module.output.target)
    page = StitchPage(empty_host_services(_Status()))
    reopened = None
    try:
        page.load_form(form)
        page.preview_button.click()
        _wait(page, qapp, catalog=True)
        assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
        target = Path(page._owner.prepared.request.module.output.target)
        shown, summary = [], page.run_bar.set_readiness_summary
        page.run_bar.set_readiness_summary = lambda text, **k: (shown.append(str(text)), summary(text, **k))[1]
        page.run_bar.startButton.click()
        _wait(page, qapp, catalog=True)
        page.run_bar.set_readiness_summary = summary
        # Latest-only progress can coalesce a fast frame stage before the GUI polls it.
        assert any(text.startswith("Running · ") for text in shown), shown
        assert any(text.startswith("Complete · ") for text in shown), shown
        assert not any("science" in text or re.fullmatch(r"[a-z]+ · \d+/\d+", text) for text in shown), shown
        assert page._prepared_revision is None  # a run uses its plan once: the next Run checks again
        payload = read_analysis_artifact(target, expected_kind=AnalysisArtifactKind.STITCH_1D)
        for name in ("intensity", "coverage", "normalization"):
            np.testing.assert_array_equal(getattr(payload, name), getattr(reference.payload, name))
        np.testing.assert_array_equal(page.curve.listDataItems()[0].xData, payload.axis("q"))
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, payload.intensity)
        assert len(set(page.browser.listed_results()) & set(page._listed)) == 1

        page.preview_dialog.close()
        page.set_field("npt_1d", "80")  # changed inputs: Run checks them itself, as Int's Run
        assert page._prepared_revision is None
        assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
        page.run_bar.startButton.click()
        _wait(page, qapp, catalog=True)
        replacement = read_analysis_artifact(target)
        assert replacement.intensity.shape == (80,)
        assert len(set(page.browser.listed_results()) & set(page._listed)) == 1
        assert not page.preview_dialog.isVisible()  # Preview stays optional
        assert page.run_bar.readinessLabel.full_text().startswith("Complete · ")
        assert page.shutdown().status is PageCleanup.CLEAN
        (tmp_path / "source").rename(tmp_path / "source-unavailable")

        reopened = StitchPage(empty_host_services(_Status()))
        reopened.browser.set_filename_filter("nothing-matches")
        reopened.open_result(target)
        _wait(reopened, qapp, catalog=True)
        assert reopened.browser.filename_filter.text() == "nothing-matches"
        assert reopened._owner.form is None
        assert reopened._owner.prepared is None
        assert not reopened.run_bar.startButton.isEnabled()
        np.testing.assert_array_equal(reopened.curve.listDataItems()[0].yData, replacement.intensity)
        reopened.open_result(reference_path)
        _wait(reopened, qapp, catalog=True)
        reopened.scientific.plot_mode.setCurrentText("Overlay")
        reopened.browser.set_current_result(str(reference_path), keep_selection=False)
        reopened.browser.set_current_result(str(target), keep_selection=True)
        _wait(reopened, qapp, catalog=True)  # the result Single let go is read back (C12)
        assert set(reopened.browser.selected_results()) == {str(reference_path), str(target)}, (reopened.browser.listed_results(), reopened.browser.current_result(), reopened.browser.selected_results())
        assert len(reopened.curve.listDataItems()) == 2
        assert reopened.curve.listDataItems()[0].opts["pen"].color().getRgb() == (31, 119, 180, 255)
        reopened.scientific.previous_frame.click()
        assert reopened.browser.listed_results().index(reopened.browser.current_result()) == 0
        assert len(reopened.browser.selected_results()) == 2
        assert len(reopened.curve.listDataItems()) == 2
        reopened.scientific.next_frame.click()
        assert reopened.browser.listed_results().index(reopened.browser.current_result()) == 1
        assert len(reopened.browser.selected_results()) == 2
        reopened.scientific.color_map.setCurrentText("viridis")
        reopened.scientific.log_scale.click()  # as on Int: the image and the curve's intensity scale
        assert reopened._view.log_scale is True and reopened._view.color_map == "viridis"
        assert reopened._view.plot_options.intensity_scale == "Log"
        assert len(reopened.curve.listDataItems()) == 2
        options = reopened.scientific.plot_options_dialog  # Int's dialog, with Stitch's Diagnostic
        assert options.isAncestorOf(reopened._diagnostic_combo)
        reopened.scientific.plot_mode.setCurrentText("Single")
        shown = reopened._current_payload()
        np.testing.assert_array_equal(reopened.curve.listDataItems()[0].yData,
                                      scaled_intensity(shown.intensity, "Log"))
        reopened._diagnostic_combo.setCurrentText("Coverage")  # Stitch's row and a view option,
        options.intensity_scale.setCurrentText("Sqrt")  # accepted together
        options.accept_button.click()
        assert reopened._diagnostic == "Coverage"  # the plot follows, not a cached trace
        assert reopened._view.plot_options.intensity_scale == "Sqrt"
        assert reopened._diagnostic_combo.currentText() == "Coverage"
        np.testing.assert_array_equal(reopened.curve.listDataItems()[0].yData,
                                      scaled_intensity(shown.coverage, "Sqrt"))
        reopened._diagnostic_combo.setCurrentText("Normalization")
        options.cancel_button.click()  # Cancel keeps the accepted Diagnostic
        assert reopened._diagnostic == "Coverage" and reopened._diagnostic_combo.currentText() == "Coverage"
        reopened._diagnostic_combo.setCurrentText("Intensity")
        options.intensity_scale.setCurrentText("Linear")
        options.accept_button.click()
        np.testing.assert_array_equal(reopened.curve.listDataItems()[0].yData, shown.intensity)
        reopened.scientific.plot_mode.setCurrentText("Single")
        assert len(reopened.browser.selected_results()) == 1
        assert len(reopened.curve.listDataItems()) == 1
    finally:
        _dispose(page, qapp)
        if reopened is not None:
            assert reopened.shutdown().status is PageCleanup.CLEAN
            reopened.deleteLater()
        qapp.processEvents()


def test_reopen_corrupt_file_cannot_grant_run_or_replace_display(qapp, tmp_path):
    malformed = tmp_path / "corrupt.nexus"
    malformed.write_text("not a NeXus artifact")
    before = malformed.read_bytes()
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(malformed)
        _wait(page, qapp)
        assert len(set(page.browser.listed_results()) & set(page._listed)) == 0
        assert not page.run_bar.startButton.isEnabled()
        assert malformed.read_bytes() == before
        assert page._owner.prepared is None
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_selecting_existing_result_fences_pending_reopen(qapp, tmp_path, monkeypatch):
    from threading import Event
    from tests.core.test_analysis_stitch_auxiliary import _publish
    from xdart.gui.tools import stitch_owner
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first, *_ = _publish(first_dir, target=tmp_path / "first.nexus")
    second, *_ = _publish(second_dir, target=tmp_path / "second.nexus")
    page = StitchPage(empty_host_services(_Status()))
    entered, release = Event(), Event()
    original = stitch_owner.read_analysis_artifact
    def select(path):
        page.results.setCurrentItem(next(page.results.item(index) for index in range(page.results.count())
            if page.results.item(index).data(QtCore.Qt.ItemDataRole.UserRole) == str(path)))
    try:
        page.open_result(first)
        _wait(page, qapp)
        page.open_result(second)
        _wait(page, qapp)
        expected_y = page.curve.listDataItems()[0].yData.copy()  # the second result's
        select(first)

        def delayed(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(stitch_owner, "read_analysis_artifact", delayed)
        page.open_result(first)
        assert entered.wait(5)
        select(second)  # read back once the pending reopen is done (C12)
        release.set()
        _wait(page, qapp)
        assert page._current_payload().inspection.path == str(second)
        assert page.browser.current_result() == str(second)
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, expected_y)
    finally:
        release.set()
        _wait(page, qapp)
        _dispose(page, qapp)
        qapp.processEvents()


def test_native_xu_displays_admitted_mapping_and_rotation_read_only(qapp, tmp_path):
    from pyFAI.detectors import detector_factory
    from xrd_tools.analysis.xu_stitch_calibration import authored_surface_calibration
    form = _form(tmp_path, "xu_hist")
    asset = authored_surface_calibration(detector=detector_factory("Pilatus300kw"),
        cch1=220., cch2=235., distance_m=.395, del_offset_deg=3., nu_offset_deg=1.,
        energy_eV=17000.018, xu_wavelength_A=12398.41984 / 17000.018,
        source_motors={"del": "gamma", "nu": "delta"}, rotation=180,
        control_domain={"del": [5., 40.], "nu": [-10., 10.]},
        domain={"del": [0., 50.], "nu": [-15., 30.]},
        rms_q=.001, condition=100., n_frames=4, n_points=200)
    asset_path = tmp_path / "authored.json"
    asset_path.write_text(json.dumps(asset, sort_keys=True, separators=(",", ":")))
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("geometry_path", str(asset_path))
        assert page._value("source_motors") == "del=gamma, nu=delta"
        assert page._value("camera") == "x+, z-"  # the asset's rotation of 180°: its unmirrored camera
        for key in ("source_motors", "camera", "geometry_kind", "poni_references"):
            assert not page._rows[key].isEnabled()
        # Raw decoding is still an actual input, independent of the fitted asset.
        assert page._rows["raw_dtype"].isEnabled()
        page.set_field("geometry_path", "")
        assert page._value("source_motors") == ""
        assert page._value("camera") == ""
        page._calibrate()
        assert page._calibration_dialog.isVisible()
        from tests.xdart.scattering.test_stitch_calibration_fit_dialog import _wait as wait_calibration
        wait_calibration(page._calibration_dialog)  # it reads the page's scan as it opens (since ebf112a4)
        page._calibration_dialog.close()
        page.set_field("backend", "pyFAI MultiGeometry")
        assert page._rows["source_motors"].isEnabled()
        assert page._rows["camera"].isEnabled()
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_stop_while_run_checks_the_inputs_stitches_nothing(qapp, tmp_path):
    from tests.xdart.tools.test_stitch_native_values import _native_form
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(_native_form(tmp_path, "multigeometry", scans="1"))
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp)
        assert len(set(page.browser.listed_results()) & set(page._listed)) == 1, page.run_bar.readinessLabel.full_text()
        target = Path(page._owner.prepared.request.module.output.target)
        before = target.read_bytes()
        page.set_field("npt_1d", "80")
        page.run_bar.startButton.click()
        # offered while checking: the Run's outputs are planned first, then each checked at its turn
        assert page.active() and page.run_bar.stopButton.isEnabled()
        page.stop()  # the port the host's Run → Stop (Ctrl+Shift+C) calls
        assert not page.run_bar.stopButton.isEnabled()
        _wait(page, qapp)
        assert page.run_bar.readinessLabel.full_text() == "Stopped before stitching"
        assert target.read_bytes() == before and len(set(page.browser.listed_results()) & set(page._listed)) == 1  # nothing replaced
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_run_checks_the_inputs_itself_and_stops_when_nothing_is_left_to_stitch(qapp, tmp_path):
    form = _form(tmp_path, "multigeometry")
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("image_stem", "missing_")  # scan 1 has no images under this stem
        _wait(page, qapp)
        assert not page.run_bar.startButton.isEnabled()
        assert "No detector images named *missing_*" in page.run_bar.readinessLabel.full_text()
        page.begin_run()  # direct API admission keeps the exact no-output diagnostic too
        _wait(page, qapp)
        assert page.run_bar.readinessLabel.full_text() == "Nothing to stitch · 1 scan skipped (Preview lists them)"
        # the Run's plan found no output, so none was checked (SKIP-REFUSED-SCANS-1224: each at its own turn)
        assert page._owner.prepared is None and page._output_targets == ()
        assert not page.browser.listed_results() and not page.preview_dialog.isVisible()
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_an_xu_preview_registers_no_edit_of_its_own(qapp, tmp_path):
    """XU-QUEUE (maintainer, 2026-10-09, item 4: trace it, then fix it as ST-TERMINAL asked). Traced
    (xu-queue-trace-file): an xrayutilities Preview's own outcome refreshed the read-only XU rows and counted that as
    an edit, so the Preview was no longer prepared for Run and a source check returning later replaced its summary
    with the readiness line. Its own outcome is now no edit unless a row changes."""
    form = _form(tmp_path, "xu_hist")
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        _wait(page, qapp)
        page.begin_preview()
        _wait(page, qapp)
        assert page._owner.prepared is not None, page.run_bar.readinessLabel.full_text()
        assert page._revision == page._action_revision  # the Preview's own outcome is no edit
        assert page._prepared_revision == page._revision  # so it stays prepared for Run
        # a Preview whose calibration changes a row (its file re-saved meanwhile) is an edit
        from pyFAI.detectors import detector_factory
        from xrd_tools.analysis.xu_stitch_calibration import (
            XuStitchCalibrationInput, authored_surface_calibration, capture_xu_stitch_calibration)
        from xrd_tools.integrate.stitch_calibration import xu_calibration_path
        asset = authored_surface_calibration(detector=detector_factory("Pilatus300kw"), cch1=220., cch2=235.,
            distance_m=.395, del_offset_deg=3., nu_offset_deg=1., energy_eV=17000.018,
            xu_wavelength_A=12398.41984 / 17000.018, source_motors={"del": "gamma", "nu": "delta"}, rotation=180,
            control_domain={"del": [5., 40.], "nu": [-10., 10.]}, domain={"del": [0., 50.], "nu": [-15., 30.]},
            rms_q=.001, condition=100., n_frames=4, n_points=200)
        resaved = tmp_path / "resaved.json"
        resaved.write_text(json.dumps(asset, sort_keys=True, separators=(",", ":")))
        revision = page._revision
        page._refresh_xu_geometry(calibration=capture_xu_stitch_calibration(
            XuStitchCalibrationInput(xu_calibration_path(str(resaved), tmp_path)), project_root=tmp_path))
        assert page._value("source_motors") == "del=gamma, nu=delta" and page._revision == revision + 1
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_native_group_queue_skips_unimaged_scan_and_stops_before_next_output(qapp, tmp_path, backend):
    form = _form(tmp_path, backend)
    spec = Path(form.spec_path)
    spec.write_text(spec.read_text() +
        "\n#S 2 ascan del 14 15 1 1\n#D today\n#P0 14 -10 17000.018\n"
        "#N 3\n#L del  nu  energy\n14 -10 17000.018\n15 -10 17000.018\n"
        "\n#S 3 ascan del 14 15 1 1\n#D today\n#P0 14 -10 17000.018\n"
        "#N 3\n#L del  nu  energy\n14 -10 17000.018\n15 -10 17000.018\n")
    if backend == "multigeometry":
        spec.write_text(spec.read_text().replace("17000.018", "12398.41984"))
    for index in range(2):
        source = Path(form.image_dir) / f"sample_scan1_{index:04d}.raw"
        (Path(form.image_dir) / f"sample_scan2_{index:04d}.raw").write_bytes(source.read_bytes())
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("image_stem", "sample_scan{scan}_")
        page.set_field("scan", "1,[1,2],3")
        page.set_field("output_family", "combined")
        page.set_field("unit", "2θ (°)")
        page.begin_preview()
        _wait(page, qapp)
        targets = page._output_targets  # each output checked at its own turn (SKIP-REFUSED-SCANS-1224)
        assert len(targets) == 2, page.run_bar.readinessLabel.full_text()
        # scan 3, typed and with no images, is output 3's refusal (his pick, 2026-12-02: "Per-output inventory")
        assert not page._plan_skipped
        assert "\n3. scan 3 · Refused: " in page.preview_text.toPlainText()
        assert "No detector images" in page.preview_text.toPlainText()
        status = page.run_bar.readinessLabel.full_text()
        assert status.startswith("3 outputs · ") and status.endswith("1 refused (Preview lists them)"), status
        # the calibration's PILATUS counter limit, a hint and never the field's value (decision 39)
        assert page._value("threshold") is None and page.build_form().threshold is None
        assert page.threshold_range._high.placeholderText() == "Auto · 1048575 (saturation)"
        assert page.build_form().conditioning == StitchConditioning("auto")
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        # the two outputs, whichever backend (XU-QUEUE: the results list also holds the browser's ".." row)
        assert len(set(page.browser.listed_results()) & set(page._listed)) == 2, page.run_bar.readinessLabel.full_text()
        status = page.run_bar.readinessLabel.full_text()
        assert re.fullmatch(r"Complete · 2 of 3 outputs · [0-9.]+ s · Refused: scan 3: .*No detector images.*",
                            status), status
        assert not page._queued_jobs
        grouped = read_analysis_artifact(targets[1])
        assert grouped.native_unit == "2th_deg"
        assert len(grouped.contributing_frames) == 4
        assert [page.frames.item(i).text() for i in range(page.frames.count())] == ["Full", "1-0", "1-1", "2-0", "2-1"]
        assert page.build_form().unit == "2th_deg"
        assert page.scientific.plot_axis.currentData() == "Q"
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, grouped.intensity)
        page.scientific.plot_axis.setCurrentIndex(page.scientific.plot_axis.findData("2theta"))
        np.testing.assert_array_equal(page.curve.listDataItems()[0].xData, grouped.radial_axis("2th_deg"))
        page.set_field("threshold_min", "4")
        assert page.build_form().conditioning == StitchConditioning("manual", 4., 1048574.)  # Auto's kept values
        page.set_field("output_path", str(tmp_path / "cancelled"))
        page.begin_preview()
        _wait(page, qapp)
        second_target = Path(page._output_targets[1])
        page.begin_run()
        page.stop()
        _wait(page, qapp)
        assert not page._queued_jobs
        assert not second_target.exists()
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def _three_outputs(tmp_path, backend="multigeometry"):
    """A native form over three scans of one SPEC file, one output each, named first, second and third, and the
    page on it; the outputs' targets in order (SKIP-REFUSED-SCANS-1224)."""
    from xrd_tools.io.output_path import resolve_finite_output_target
    form = _form(tmp_path, backend)
    spec = Path(form.spec_path)
    energy = "12398.41984" if backend == "multigeometry" else "17000.018"
    spec.write_text(spec.read_text().replace("17000.018", energy) + "".join(
        f"\n#S {scan} ascan del 14 15 1 1\n#D today\n#P0 14 -10 {energy}\n"
        f"#N 3\n#L del  nu  energy\n14 -10 {energy}\n15 -10 {energy}\n" for scan in (2, 3)))
    for source in Path(form.image_dir).glob("sample_scan1_*.raw"):
        for scan in (2, 3):
            (Path(form.image_dir) / source.name.replace("scan1", f"scan{scan}")).write_bytes(source.read_bytes())
    page = StitchPage(empty_host_services(_Status()))
    _fill_native(page, form)
    page.set_field("image_stem", "sample_scan{scan}_")
    page.set_field("scan", "1,2,3")
    page.set_field("output_family", "first;second;third")
    folder = Path(form.output_path).parent
    return page, [resolve_finite_output_target(folder, name, operation_token="stitch-1d")
                  for name in ("first", "second", "third")]


@pytest.mark.parametrize("displacement", ("empty", "moved", "linked_back"))
def test_a_shared_save_folder_leaving_project_stops_the_stitch_queue(
        qapp, tmp_path, monkeypatch, displacement):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    probe = tmp_path / "symlink-probe"
    try:
        probe.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this platform cannot create source symlinks")
    probe.unlink()

    page, (first, _, third) = _three_outputs(project)
    original_folder = (outside if displacement == "moved" else project) / "first-result"
    redirected = original_folder if displacement == "moved" else outside
    run = StitchOperationExecution.run
    try:
        def move_save_path(execution, **kwargs):
            result = run(execution, **kwargs)
            if Path(execution.request.module.output.target) == first:
                first.parent.rename(original_folder)
                if displacement == "linked_back":
                    (outside / first.name).symlink_to(original_folder / first.name)
                first.parent.symlink_to(redirected, target_is_directory=True)
            return result

        monkeypatch.setattr(StitchOperationExecution, "run", move_save_path)
        page.begin_run()
        _wait(page, qapp)
        label = page.run_bar.readinessLabel.full_text()
        assert (original_folder / first.name).is_file()
        assert not tuple(outside.rglob("*.xye")), label
        assert not tuple(redirected.glob("*third*.nexus"))
        assert label.startswith("OUTPUT_OUTSIDE_PROJECT:"), label
        assert third.name not in label and "1 of 3 outputs saved" in label
    finally:
        _dispose(page, qapp)


def test_stitch_does_not_check_an_unreached_groups_spec_path(qapp, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    page, (first, second, third) = _three_outputs(project)
    try:
        form = page.build_form()
        source = Path(form.source_selection.paths[0])
        alias = source.with_name("second-spec")
        third_source = source.with_name("third-spec")
        outside = tmp_path / "outside-spec"
        for path in (outside, third_source):
            path.write_bytes(source.read_bytes())
        try:
            alias.symlink_to(source)
        except OSError:
            pytest.skip("this platform cannot create source symlinks")
        page.set_sources([str(source), str(alias), str(third_source)])
        page.set_field("image_stem", "sample_scan{scan}_")
        page.set_field("scan", "1")
        _wait(page, qapp)
        run = StitchOperationExecution.run

        def move_second_source(execution, **kwargs):
            result = run(execution, **kwargs)
            if Path(execution.request.module.output.target) == first:
                alias.unlink()
                alias.symlink_to(outside)
            return result

        monkeypatch.setattr(StitchOperationExecution, "run", move_second_source)
        page.run_bar.startButton.click()
        _wait(page, qapp)
        assert first.is_file() and third.is_file() and not second.exists(), page.run_bar.readinessLabel.full_text()
        assert f"{second.name}: SOURCE_OUTSIDE_PROJECT" in page.run_bar.readinessLabel.toolTip()
    finally:
        _dispose(page, qapp)


def test_stitch_all_skips_a_scan_whose_raw_layout_is_invalid(qapp, tmp_path):
    from xrd_tools.io.output_path import resolve_finite_output_target

    page, (explicit_first, _, _) = _three_outputs(tmp_path)
    try:
        form = page.build_form()
        (Path(form.source_selection.image_dir) / "sample_scan2_0000.raw").write_bytes(b"")
        page.set_field("output_family", "")
        page.set_field("scan_mode", "Stitch All")
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp)
        first, second, third = (
            resolve_finite_output_target(explicit_first.parent, f"sample_scan{scan}", operation_token="stitch-1d")
            for scan in (1, 2, 3)
        )
        assert first.is_file() and third.is_file() and not second.exists(), page.run_bar.readinessLabel.full_text()
        page.begin_preview()
        _wait(page, qapp)
        assert "Skipped scans" in page.preview_text.toPlainText()
        assert "raw detector layout does not match the exact file size" in page.preview_text.toPlainText()
    finally:
        _dispose(page, qapp)


def test_a_present_but_incomplete_scan_is_its_outputs_refusal_and_the_others_run(qapp, tmp_path):
    """Codex's terminal review, finite source plan: scan 2 is in the file but one of its images is missing. Output 2
    is refused, named; outputs 1 and 3 are stitched. Before, the up-front search refused the whole Run."""
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        (Path(page.build_form().source_selection.image_dir) / "sample_scan2_0000.raw").unlink()
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=90)
        label = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and third.is_file() and not second.exists(), label
        assert f"Refused: {second.name}: " in page.run_bar.readinessLabel.toolTip(), label
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_typed_scan_not_in_the_file_is_its_outputs_refusal_and_keeps_the_names_bound(qapp, tmp_path):
    """Scans 1, 9 and 3, named first, second and third, where the file has no scan 9: output 2 (second) is refused
    with the reason, and the third name stays on scan 3. Before, the whole Run was refused."""
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        page.set_field("scan", "1,9,3")
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=90)
        label = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and third.is_file() and not second.exists(), label
        tooltip = page.run_bar.readinessLabel.toolTip()
        assert f"Refused: {second.name}: " in tooltip and "scan 9 is not present" in tooltip, tooltip
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_combined_output_with_an_imageless_member_is_refused_whole_at_its_turn(qapp, tmp_path):
    """Scans 1, [1,2] and 3 where scan 2 has no images: the combined output is refused whole, never stitched from scan
    1 alone, and names why; outputs 1 and 3 are stitched."""
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        for path in Path(page.build_form().source_selection.image_dir).glob("sample_scan2_*.raw"):
            path.unlink()
        page.set_field("scan", "1,[1,2],3")
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=90)
        label = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and third.is_file() and not second.exists(), label
        tooltip = page.run_bar.readinessLabel.toolTip()
        assert f"Refused: {second.name}: " in tooltip and "No detector images named" in tooltip, tooltip
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_lone_combined_output_with_an_imageless_member_is_refused_whole(qapp, tmp_path):
    """One output of scans [1,2] where scan 2 has no images: refused whole with the reason, nothing stitched from scan 1
    alone."""
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        for path in Path(page.build_form().source_selection.image_dir).glob("sample_scan2_*.raw"):
            path.unlink()
        page.set_field("scan", "[1,2]")
        page.set_field("output_family", "together")
        _wait(page, qapp)
        page.begin_run()
        _wait(page, qapp, timeout=90)
        label = page.run_bar.readinessLabel.full_text()
        folder = first.parent
        assert not list(folder.glob("*.nexus")) and "No detector images" in label, label
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_scan_that_fills_in_before_its_turn_is_stitched(qapp, tmp_path, monkeypatch):
    """A growing folder: scan 3's images are missing when the Run plans its outputs and arrive while output 1 is
    stitched. Output 3 is checked at its own turn, through the per-group resolver, and stitched."""
    run, kept = StitchOperationExecution.run, {}
    page, (first, second, third) = _three_outputs(tmp_path)
    images = Path(page.build_form().source_selection.image_dir)
    for path in images.glob("sample_scan3_*.raw"):
        kept[path] = path.read_bytes()
        path.unlink()

    def stitched(self, **kwargs):
        result = run(self, **kwargs)
        for path, data in kept.items():  # output 1 stitched: scan 3's images arrive
            path.write_bytes(data)
        return result
    monkeypatch.setattr(StitchOperationExecution, "run", stitched)
    try:
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=90)
        label = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and second.is_file() and third.is_file(), label
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_stitch_run_checks_each_output_at_its_turn_and_skips_one_refused(qapp, tmp_path, monkeypatch):
    """The maintainer, 2026-12-01: "if one e scan is refused it should go on to the next" and "it makes sense to do
    per scan checks as they are processed". Output 1 is stitched before output 3's scan is even read; a foreign file
    at output 2's target refuses output 2 at its own turn, left untouched, and outputs 1 and 3 are stitched; the
    status counts them and names output 2 with its reason. Before, the one check of every output refused the whole
    Run before anything was stitched."""
    from xrd_tools.analysis import stitch_native_values
    events, read, run = [], stitch_native_values.run_metadata_table, StitchOperationExecution.run

    def table(plan, **kwargs):
        events.append(("read", plan.source.options.get("scan")))
        return read(plan, **kwargs)

    def stitched(self, **kwargs):
        events.append(("run", Path(self.request.module.output.target).name))
        return run(self, **kwargs)
    monkeypatch.setattr(stitch_native_values, "run_metadata_table", table)
    monkeypatch.setattr(StitchOperationExecution, "run", stitched)
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        second.write_bytes(b"an operator's own file")
        page.begin_run()
        _wait(page, qapp, timeout=90)
        status = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and third.is_file() and second.read_bytes() == b"an operator's own file", status
        assert re.fullmatch(r"Complete · 2 of 3 outputs · [0-9.]+ s · Refused: second_stitch1d\.nexus: "
                            r"OUTPUT_NOT_PREVIOUS_ANALYSIS: Output 2 \(second\): second_stitch1d\.nexus is not a "
                            r"Stitch 1D result that Replace can overwrite \(.*", status), status
        assert "Refused: second_stitch1d.nexus: OUTPUT_NOT_PREVIOUS_ANALYSIS" in page.run_bar.readinessLabel.toolTip()
        assert [name for kind, name in events if kind == "run"] == [first.name, third.name]
        assert events.index(("run", first.name)) < events.index(("read", "3.1")), events
        assert not page._queued_jobs and page._job_output is None
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_stitch_run_refuses_a_changed_automatic_name_at_its_turn(qapp, tmp_path, monkeypatch):
    from xrd_tools.io.output_path import resolve_finite_output_target

    page, (explicit_first, _, _) = _three_outputs(tmp_path)
    page.set_field("output_family", "")
    folder = explicit_first.parent
    first, second, third, changed = (
        resolve_finite_output_target(folder, name, operation_token="stitch-1d")
        for name in ("sample_scan1", "sample_scan2", "sample_scan3", "sample_scan2_changed")
    )
    form = page.build_form()
    run = StitchOperationExecution.run

    def rename_after_first(execution, **kwargs):
        result = run(execution, **kwargs)
        if Path(execution.request.module.output.target) == first:
            for path in Path(form.source_selection.image_dir).glob("sample_scan2_*.raw"):
                path.rename(path.with_name(path.name.replace("scan2_", "scan2_changed_")))
        return result

    monkeypatch.setattr(StitchOperationExecution, "run", rename_after_first)
    try:
        page.begin_run()
        _wait(page, qapp)
        assert first.is_file() and third.is_file(), page.run_bar.readinessLabel.full_text()
        assert not second.exists() and not changed.exists()
        assert f"Refused: {second.name}: OUTPUT_NAME_CHANGED" in page.run_bar.readinessLabel.toolTip()
    finally:
        _dispose(page, qapp)


def test_append_exports_kept_companions_and_preserves_the_problem_summary(qapp, tmp_path):
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        page.begin_run()
        _wait(page, qapp)
        assert all(path.is_file() for path in (first, second, third))
        first.unlink()
        second.write_bytes(b"keep this foreign output")
        keep = third.read_bytes()
        xye = third.with_name(f"iq_{third.stem}.xye")
        xye.unlink()
        page.begin_run()
        _wait(page, qapp)
        assert first.is_file() and second.read_bytes() == b"keep this foreign output"
        assert third.read_bytes() == keep and xye.is_file()
        label = page.run_bar.readinessLabel
        assert label.full_text().startswith("Complete · 1 of 3 outputs")
        assert f"Refused: {second.name}: OUTPUT_NOT_PREVIOUS_ANALYSIS" in label.toolTip()
        assert label.toolTip().startswith("1 of 3 outputs saved\n")
    finally:
        _dispose(page, qapp)


def test_append_backfills_a_kept_companion_after_the_next_run_refuses(qapp, tmp_path, monkeypatch):
    from xrd_tools.analysis import stitch_native_values

    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        page.begin_run()
        _wait(page, qapp)
        companion = first.with_name(f"iq_{first.stem}.xye")
        companion.unlink()
        second.unlink()
        third.unlink()
        create_directory = stitch_native_values.create_native_output_directory

        def populate_second_target(request):
            create_directory(request)
            if Path(request.module.output.target) == second:
                second.write_bytes(b"new foreign output")

        monkeypatch.setattr(stitch_native_values, "create_native_output_directory", populate_second_target)
        page.begin_run()
        _wait(page, qapp)
        assert third.is_file() and second.read_bytes() == b"new foreign output"
        assert f"Refused: {second.name}:" in page.run_bar.readinessLabel.toolTip()
        assert companion.is_file()
    finally:
        _dispose(page, qapp)


def test_stitch_continues_after_one_groups_source_resolves_outside_project(qapp, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    page, (first, second, third) = _three_outputs(project)
    form = page.build_form()
    run = StitchOperationExecution.run
    probe = tmp_path / "symlink-probe"
    try:
        probe.symlink_to(project)
    except OSError:
        _dispose(page, qapp)
        pytest.skip("this platform cannot create source symlinks")
    probe.unlink()

    def move_second_raw(execution, **kwargs):
        result = run(execution, **kwargs)
        if Path(execution.request.module.output.target) == first:
            path = Path(form.source_selection.image_dir) / "sample_scan2_0000.raw"
            outside = path.rename(tmp_path / path.name)
            path.symlink_to(outside)
        return result

    monkeypatch.setattr(StitchOperationExecution, "run", move_second_raw)
    try:
        page.begin_run()
        _wait(page, qapp)
        assert f"Refused: {second.name}: INPUT_OUTSIDE_PROJECT" in page.run_bar.readinessLabel.toolTip()
        assert first.is_file() and third.is_file() and not second.exists()
    finally:
        _dispose(page, qapp)


def test_stitch_stops_on_a_shared_runtime_refusal_at_the_next_turn(qapp, tmp_path, monkeypatch):
    import importlib.metadata

    page, (first, second, third) = _three_outputs(tmp_path, "xu_hist")
    run = StitchOperationExecution.run
    actual_version = importlib.metadata.version
    unavailable = threading.Event()

    def runtime_version(name):
        return "0.0" if name == "xrayutilities" and unavailable.is_set() else actual_version(name)

    def make_runtime_unavailable(execution, **kwargs):
        result = run(execution, **kwargs)
        if Path(execution.request.module.output.target) == first:
            unavailable.set()
        return result

    monkeypatch.setattr(importlib.metadata, "version", runtime_version)
    monkeypatch.setattr(StitchOperationExecution, "run", make_runtime_unavailable)
    try:
        page.begin_run()
        _wait(page, qapp)
        status = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and not second.exists() and not third.exists(), status
        assert status.startswith("XU_RUNTIME_UNSUPPORTED:"), status
        assert "1 of 3 outputs saved" in status and third.name not in status
    finally:
        _dispose(page, qapp)


@pytest.mark.parametrize(("backend", "asset", "code"), [
    ("xu_hist", "calibration", "XU_CALIBRATION_IDENTITY_MISMATCH"),
    ("xu_hist", "missing calibration", "XU_CALIBRATION_UNAVAILABLE"),
    ("multigeometry", "calibration", "GEOMETRY_HASH_MISMATCH"),
    ("multigeometry", "missing calibration", "GEOMETRY_UNAVAILABLE"),
    ("multigeometry", "mask", "MASK_IDENTITY_MISMATCH"),
    ("multigeometry", "missing mask", "MASK_UNAVAILABLE"),
    ("multigeometry", "unreadable mask", "MASK_UNAVAILABLE"),
    ("multigeometry", "dark", "DARK_IDENTITY_MISMATCH"),
    ("multigeometry", "flat", "FLAT_IDENTITY_MISMATCH"),
])
def test_a_stitch_asset_changed_after_preflight_stops_the_queue(qapp, tmp_path, monkeypatch, backend, asset, code):
    page, targets = _three_outputs(tmp_path, backend)
    run = StitchOperationExecution.run
    seen = []
    role = asset.split()[-1]
    image = tmp_path / f"{role}.npy"
    if role in {"mask", "dark", "flat"}:
        np.save(image, np.ones((195, 487)) if role == "flat" else np.zeros((195, 487), dtype=bool))
        page.set_field(f"{role}_path", str(image))

    def exercise(execution, **kwargs):
        target = Path(execution.request.module.output.target)
        if target == targets[0]:
            plan = execution.request.plan
            if role == "calibration":
                original = (tmp_path / plan.calibration.resolved_relative_path if backend == "xu_hist"
                            else Path(plan.geometry.resolved_path))
                if asset.startswith("missing"):
                    original.unlink()
                elif backend == "xu_hist":
                    replacement = original.with_name("replacement.json")
                    replacement.write_bytes(original.read_bytes())
                    replacement.replace(original)
                else:
                    original.write_bytes(original.read_bytes() + b"\n")
            elif asset.startswith("missing"):
                image.unlink()
            elif asset.startswith("unreadable"):
                image.write_bytes(b"an unreadable mask")
            else:
                pixels = np.load(image)
                pixels[40, 50] = 2 if role == "flat" else 1
                np.save(image, pixels)
        result = run(execution, **kwargs)
        seen.append((target, result.terminal.code))
        return result

    monkeypatch.setattr(StitchOperationExecution, "run", exercise)
    try:
        page.begin_run()
        _wait(page, qapp)
        status = page.run_bar.readinessLabel.full_text()
        assert seen and seen[0] == (targets[0], code), (status, seen)
        assert seen == [(targets[0], code)] and not any(path.exists() for path in targets), (status, seen)
        assert status.startswith(f"refused: {code}"), status
        assert not any(path.name in status for path in targets[1:]), status
    finally:
        _dispose(page, qapp)


@pytest.mark.parametrize("code", ["STITCH_GI_REFRACTION_HELD", "GI_CALIBRATION_SETUP_INVALID",
                                  "GI_CALIBRATION_PRE_FRAME", "GEOMETRY_REVISION_CHANGED"])
def test_a_form_wide_refusal_added_in_1225_stops_the_stitch_queue_at_the_first(qapp, tmp_path, code):
    """1.2.25's refusals of what every output shares (refraction held, the GI calibration's setup or camera frame, the
    geometry changed) stop the queue once, as the other shared refusals do, rather than naming every output."""
    from xrd_tools.analysis.stitch_values import StitchToolPreflightRefused

    page, (first, second, third) = _three_outputs(tmp_path)
    calls = []

    def refusing(*_args, **_kwargs):
        calls.append(code)
        raise StitchToolPreflightRefused(code, "injected")
    page._owner._preflight_runner = refusing
    try:
        page.begin_run()
        _wait(page, qapp)
        status = page.run_bar.readinessLabel.full_text()
        assert calls == [code], status
        assert status.startswith(f"{code}:"), status
        assert not first.exists() and not second.exists() and not third.exists()
    finally:
        _dispose(page, qapp)


def test_stitch_retry_finishes_the_saved_output_without_resuming_the_queue(qapp, tmp_path, monkeypatch):
    from xrd_tools.analysis import stitch_operation

    page, (first, second, third) = _three_outputs(tmp_path)
    read = stitch_operation.read_analysis_artifact
    pending = threading.Event()

    def temporarily_unreadable(path, **kwargs):
        if Path(path) == first and kwargs.get("expected_receipt") is not None and not pending.is_set():
            pending.set()
            raise OSError("the commit could not be read back yet")
        return read(path, **kwargs)

    monkeypatch.setattr(stitch_operation, "read_analysis_artifact", temporarily_unreadable)
    try:
        page.begin_run()
        _pump_until(qapp, lambda: page.retry_button.isEnabled() and page.retry_button.isVisibleTo(page))
        assert pending.is_set() and first.is_file() and not second.exists() and not third.exists()
        original = first.read_bytes()
        page.begin_preview()
        assert page.retry_button.isEnabled()
        page.retry_button.click()
        _wait(page, qapp)
        assert first.read_bytes() == original and not second.exists() and not third.exists()
        assert page.run_bar.readinessLabel.full_text().startswith("Complete · 2 frames")
    finally:
        _dispose(page, qapp)


def test_a_stitch_output_its_own_run_refuses_is_skipped_and_named(qapp, tmp_path, monkeypatch):
    """A refusal returned by output 2's own run (its output's Replace or lease, after its check) skips output 2: output
    3 is still stitched and the status names output 2 with its code and reason. Before, the queue stopped there."""
    from xrd_tools.analysis.module_transaction import ModuleTerminalResult
    from xrd_tools.analysis.stitch_operation import StitchOperationResult
    attempts, run = [], StitchOperationExecution.run

    def refuse_second(self, **kwargs):
        attempts.append(Path(self.request.module.output.target).name)
        if len(attempts) == 2:
            return StitchOperationResult(self.request, ModuleTerminalResult(
                self.request.module, ModuleDisposition.REFUSED, "OUTPUT_EXISTS",
                diagnostic="a file appeared at the output"))
        return run(self, **kwargs)
    monkeypatch.setattr(StitchOperationExecution, "run", refuse_second)
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        page.begin_run()
        _wait(page, qapp, timeout=90)
        status = page.run_bar.readinessLabel.full_text()
        assert attempts == [first.name, second.name, third.name], status
        assert first.is_file() and third.is_file() and not second.exists(), status
        assert re.fullmatch(r"Complete · 2 of 3 outputs · [0-9.]+ s · Refused: second_stitch1d\.nexus: "
                            r"OUTPUT_EXISTS: a file appeared at the output", status), status
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_stitch_preview_lists_a_refused_output_and_goes_on(qapp, tmp_path):
    """Preview visits every output: a refused one is listed under its own number with its reason, the outputs after
    it are still checked and listed, and the status counts it. Nothing is stitched. Before, the Preview was refused
    at the first refused output."""
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        second.write_bytes(b"an operator's own file")
        page.begin_preview()
        _wait(page, qapp, timeout=90)
        status = page.run_bar.readinessLabel.full_text()  # the run bar shows what follows "Ready · <mode> · "
        assert status.startswith("3 outputs · ") and status.endswith(" 1 refused (Preview lists them)"), status
        text = page.preview_text.toPlainText()
        assert text.startswith("3 stitched outputs") and f"\n1. {first.name} · 2 frames" in text, text
        assert (f"\n2. {second.name} · Refused: OUTPUT_NOT_PREVIOUS_ANALYSIS: Output 2 (second): {second.name} is not "
                "a Stitch 1D result that Replace can overwrite (") in text, text
        assert f"\n3. {third.name} · 2 frames" in text, text
        assert page._output_targets == (str(first), str(third))
        assert not first.exists() and not third.exists() and second.read_bytes() == b"an operator's own file"
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def _pump_until(qapp, done, timeout=60):
    until = time.monotonic() + timeout
    while not done() and time.monotonic() < until:
        qapp.processEvents()
        time.sleep(.005)
    assert done()


def test_stop_while_an_outputs_check_is_held_stitches_nothing_after_it(qapp, tmp_path, monkeypatch):
    """Stop while output 2 is checked: its check finishes (the owner cannot cancel a finite check), nothing is stitched
    after it, and the status says what the queue had done."""
    from xrd_tools.analysis import stitch_native_values
    read, held, release = stitch_native_values.run_metadata_table, threading.Event(), threading.Event()

    def table(plan, **kwargs):
        if plan.source.options.get("scan") == "2.1":
            held.set()
            release.wait(10)
        return read(plan, **kwargs)
    monkeypatch.setattr(stitch_native_values, "run_metadata_table", table)
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        page.begin_run()
        _pump_until(qapp, held.is_set)
        page.stop()
        assert not page.run_bar.stopButton.isEnabled()
        release.set()
        _wait(page, qapp, timeout=90)
        assert page.run_bar.readinessLabel.full_text() == "Stopped before stitching · 1 of 3 outputs saved"
        assert first.is_file() and not second.exists() and not third.exists()
        assert not page._queued_jobs and page._job_output is None
    finally:
        release.set()
        _dispose(page, qapp)
        qapp.processEvents()


def test_stop_while_an_output_runs_cancels_it_and_starts_no_other(qapp, tmp_path, monkeypatch):
    """Stop while output 1 runs: its run is cancelled, and outputs 2 and 3 never start."""
    from xrd_tools.analysis.module_transaction import ModuleTerminalResult
    from xrd_tools.analysis.stitch_operation import StitchOperationResult
    started = []

    def run(self, *, cancel_token=None, **kwargs):
        started.append(Path(self.request.module.output.target).name)
        deadline = time.monotonic() + 10
        while not cancel_token.is_set():
            if time.monotonic() > deadline:
                raise AssertionError("Stop never reached the operation")
            time.sleep(.005)
        return StitchOperationResult(self.request, ModuleTerminalResult(
            self.request.module, ModuleDisposition.CANCELLED, "CANCELLED"))
    monkeypatch.setattr(StitchOperationExecution, "run", run)
    page, (first, second, third) = _three_outputs(tmp_path)
    try:
        page.begin_run()
        _pump_until(qapp, lambda: bool(started))
        page.stop()
        _wait(page, qapp, timeout=60)
        for _ in range(20):  # nothing further starts
            qapp.processEvents()
            time.sleep(.01)
        assert started == [first.name] and not page._queued_jobs and page._job_output is None
        assert page.run_bar.readinessLabel.full_text().startswith("cancelled"), page.run_bar.readinessLabel.full_text()
        assert not first.exists() and not second.exists() and not third.exists()
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_refusal_every_stitch_output_shares_stops_the_queue(qapp, tmp_path, monkeypatch):
    """A refusal of what every output shares (here the Save Path's folder, replaced by a file while output 1 is
    stitched) would refuse each later output in the same way: the queue stops at output 2's check and says what it
    had done. (A source gone missing is output 2's own failure, skipped: only what every output shares stops.)"""
    run, saved = StitchOperationExecution.run, tmp_path / "saved"

    def stitched(self, **kwargs):
        result = run(self, **kwargs)
        folder = Path(self.request.module.output.target).parent
        if folder.is_dir():  # output 1 stitched: its folder moved away, a file in its place
            folder.rename(saved)
            folder.write_bytes(b"not a folder")
        return result
    monkeypatch.setattr(StitchOperationExecution, "run", stitched)
    page, (first, _second, _third) = _three_outputs(tmp_path)
    try:
        page.begin_run()
        _wait(page, qapp, timeout=90)
        status = page.run_bar.readinessLabel.full_text()
        assert status.startswith("OUTPUT_PARENT_UNAVAILABLE: ") and status.endswith(" · 1 of 3 outputs saved"), status
        assert (saved / first.name).is_file() and len(list(saved.glob("*.nexus"))) == 1 and not page._queued_jobs
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_native_group_queue_continues_after_a_worker_failure(qapp, tmp_path, monkeypatch):
    """A failed output is named in the Run summary and the next prepared output still runs through the owner."""
    form = _form(tmp_path, "multigeometry")
    spec = Path(form.spec_path)
    spec.write_text(spec.read_text().replace("17000.018", "12398.41984") +
        "\n#S 2 ascan del 14 15 1 1\n#D today\n#P0 14 -10 12398.41984\n"
        "#N 3\n#L del  nu  energy\n14 -10 12398.41984\n15 -10 12398.41984\n")
    for source in Path(form.image_dir).glob("sample_scan1_*.raw"):
        (Path(form.image_dir) / source.name.replace("scan1", "scan2")).write_bytes(source.read_bytes())

    attempts, completed = [], []
    real_run = StitchOperationExecution.run

    def fail_first(self, **kwargs):
        target = str(self.request.module.output.target)
        attempts.append(target)
        if len(attempts) == 1:
            raise RuntimeError("first Stitch output failed")
        result = real_run(self, **kwargs)
        completed.append(target)
        return result

    monkeypatch.setattr(StitchOperationExecution, "run", fail_first)
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("image_stem", "sample_scan{scan}_")
        page.set_field("scan", "1,2")
        page.set_field("output_family", "failed;continued")
        page.begin_preview()
        _wait(page, qapp)
        targets = list(page._output_targets)
        assert len(targets) == 2, page.run_bar.readinessLabel.full_text()
        page.begin_run()
        _wait(page, qapp, timeout=60)
        status = page.run_bar.readinessLabel.full_text()
        assert attempts == targets
        assert completed == targets[1:]
        assert Path(targets[0]).name in status and "first Stitch output failed" in status
        assert not page._queued_jobs
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


@pytest.mark.parametrize("mode", ("1d", "2d"))
def test_append_on_a_blank_page_displays_the_existing_result(qapp, tmp_path, mode):
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = replace(_native_form(tmp_path, "multigeometry", scans="1"), mode=mode,
                   npt_rad_2d=32, npt_azim_2d=24)
    request = prepare_stitch_tool(form).request
    result = run_stitch_operation(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED
    target = Path(request.module.output.target)
    before = (target.stat().st_ino, target.stat().st_mtime_ns, target.read_bytes())
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        _wait(page, qapp)  # Source discovery must finish before the real Run button is enabled.
        assert page._current_payload() is None
        assert page.run_bar.startButton.isEnabled()
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        payload = page._current_payload()
        assert payload is not None, (page.run_bar.readinessLabel.full_text(),
                                    page._action_view_revision, page._view_revision)
        assert payload.result_fingerprint == result.payload.result_fingerprint
        assert page.frames.count() > 0 and page.curve.listDataItems()
        assert page.run_bar.readinessLabel.full_text().startswith("Up to date")
        assert (target.stat().st_ino, target.stat().st_mtime_ns, target.read_bytes()) == before
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


@pytest.mark.parametrize("mode,unit,prefix", (("1d", "q_A^-1", "iq"), ("2d", "q_A^-1", "iq"),
                                            ("1d", "2th_deg", "itth"), ("2d", "2th_deg", "itth")))
def test_stitch_run_exports_stored_profile_and_empty_click_keeps_it(qapp, tmp_path, mode, unit, prefix):
    from tests.xdart.tools.test_stitch_native_values import _native_form
    from xrd_tools.io.export import read_xye
    form = replace(_native_form(tmp_path, "multigeometry", scans="1"), mode=mode, unit=unit,
                   npt_rad_2d=32, npt_azim_2d=24)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.resize(1400, 850)
        page.show()
        page.load_form(form)
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        payload = page._current_payload()
        assert payload is not None, page.run_bar.readinessLabel.full_text()
        target = Path(payload.inspection.path)
        xye = target.with_name(f"{prefix}_{target.stem}.xye")
        assert xye.is_file(), page.run_bar.readinessLabel.full_text()
        # Ordinary browsing remains read-only; only Run/Append publishes companions.
        xye_before = xye.stat().st_ino, xye.stat().st_mtime_ns, xye.read_bytes()
        page.open_result(target)
        _wait(page, qapp)
        assert (xye.stat().st_ino, xye.stat().st_mtime_ns, xye.read_bytes()) == xye_before
        profile = payload if mode == "1d" else payload.profile
        x, y, sigma = read_xye(xye)
        radial = profile.axes[0][1]
        for actual, expected in ((x, radial), (y, profile.intensity),
                                 (sigma, np.sqrt(np.abs(np.asarray(profile.intensity, dtype=float)))
                                  if profile.sigma is None else profile.sigma)):
            np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=0, equal_nan=True)
        nexus_before = target.stat().st_ino, target.stat().st_mtime_ns, target.read_bytes()
        curve_before = [(item.xData.copy(), item.yData.copy()) for item in page.curve.listDataItems()]
        assert curve_before
        chosen = page.browser.current_result(), page.browser.selected_results()
        blank = QtCore.QPoint(15, page.results.viewport().height() - 10)
        assert not page.results.indexAt(blank).isValid()
        QtTest.QTest.mouseClick(page.results.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=blank)
        qapp.processEvents()
        assert (page.browser.current_result(), page.browser.selected_results()) == chosen
        after = [(item.xData, item.yData) for item in page.curve.listDataItems()]
        assert len(after) == len(curve_before)
        for actual, expected in zip(after, curve_before, strict=True):
            for values, prior in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(values, prior)
        xye.unlink()  # Append backfills the export without repeating scientific publication.
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        assert xye.is_file() and page.run_bar.readinessLabel.full_text().startswith("Up to date")
        assert (target.stat().st_ino, target.stat().st_mtime_ns, target.read_bytes()) == nexus_before
        xye.unlink()
        xye.mkdir()  # A real export failure keeps the committed science/display and reports it.
        page.run_bar.startButton.click()
        _wait(page, qapp)
        assert "XYE_EXPORT_FAILED" in page.run_bar.readinessLabel.full_text()
        assert page._current_payload() is not None
        assert (target.stat().st_ino, target.stat().st_mtime_ns, target.read_bytes()) == nexus_before
        xye.rmdir()
        if mode == "1d" and unit == "q_A^-1":
            import os
            os.link(target, xye)
            page.run_bar.startButton.click()
            _wait(page, qapp)
            assert "XYE_EXPORT_FAILED" in page.run_bar.readinessLabel.full_text()
            assert (target.stat().st_ino, target.stat().st_mtime_ns, target.read_bytes()) == nexus_before
            assert os.path.samefile(target, xye)
            xye.unlink()
    finally:
        _wait(page, qapp)
        _dispose(page, qapp)
        qapp.processEvents()


def test_append_skips_the_outputs_already_stitched_and_replace_stitches_them_again(qapp, tmp_path):
    """Maintainer, 2026-09-29: "the append/overwrite button was disabled. all this should do is skip if
    something has already been processed with the same settings as before, else overwrite"."""
    import os
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = _native_form(tmp_path, "multigeometry", scans="1,2")
    page = StitchPage(empty_host_services(_Status()))
    summary = page.run_bar.set_readiness_summary
    try:
        page.load_form(form)
        _wait(page, qapp)
        assert page.run_bar.writeModeButton.isEnabled()
        assert page.run_bar.write_mode() == "Append"
        assert page.run_bar.writeModeButton.toolTip().startswith("Append: skip each output already stitched")
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        targets = [Path(target) for target in page._output_targets]
        assert len(targets) == 2 and all(target.is_file() for target in targets)

        def revisions():
            return [(os.stat(target).st_ino, os.stat(target).st_mtime_ns) for target in targets]

        stitched = revisions()
        exports = [target.with_name(f"iq_{target.stem}.xye") for target in targets]
        assert all(path.is_file() for path in exports)
        for path in exports:
            path.unlink()
        shown = []
        page.run_bar.set_readiness_summary = lambda text, **k: (shown.append(str(text)), summary(text, **k))[1]
        page.browser.set_filename_filter("nothing-matches")
        page.run_bar.startButton.click()  # nothing changed: nothing is stitched
        _wait(page, qapp)
        assert page.browser.filename_filter.text() == "nothing-matches"
        assert revisions() == stitched
        assert all(path.is_file() for path in exports)
        assert page.run_bar.readinessLabel.full_text().startswith(
            "Up to date · 2 outputs already stitched with these settings (Replace ⇄ stitches again)")
        # The SPEC file grows by a later scan, and scan 2 now reads another angle: only its output changed.
        spec = Path(form.spec_path)
        text = spec.read_text()
        start, end = text.index("#S 2 "), text.index("#S 3 ")
        spec.write_text(text[:start] + text[start:end].replace("\n15 -10", "\n15.5 -10", 1) + text[end:]
                        + "\n#S 9 ascan del 14 15 1 1\n#D today\n#P0 14 -10\n#N 2\n#L del  nu\n14 -10\n15 -10\n")
        exports[0].unlink()  # A mixed queue also backfills the unchanged output's companion.
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        now = revisions()
        assert now[0] == stitched[0] and now[1] != stitched[1]
        assert all(path.is_file() for path in exports)
        # each output checked at its own turn: the kept one counted, the changed one run as output 2 of 2
        assert any(text.startswith("Running · Stitch 1D · 2/2 · 1 already stitched, skipped") for text in shown), shown
        status = page.run_bar.readinessLabel.full_text()
        assert status.startswith("Complete · 2 frames") and "· 1 already stitched, skipped" in status, status
        page.begin_preview()
        _wait(page, qapp)
        listed = page.preview_text.toPlainText()
        assert listed.startswith("2 stitched outputs · 2 already stitched with these settings (Append skips them)")
        assert listed.count(" · already stitched") == 2
        page.preview_dialog.close()
        targets[0].unlink()  # removed after Preview: the Run that takes Preview's check stitches it again
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        assert targets[0].is_file() and revisions()[1] == now[1], page.run_bar.readinessLabel.full_text()
        page.run_bar.writeModeButton.click()  # Replace: every output again
        assert page.run_bar.write_mode() == "Overwrite"
        assert page.run_bar.writeModeButton.toolTip().startswith("Replace: stitch every output again")
        before = revisions()
        page.run_bar.startButton.click()
        _wait(page, qapp, timeout=60)
        assert all(after != earlier for after, earlier in zip(revisions(), before))
        document = page.settings()  # the choice is saved with the page's settings
        assert document["write_mode"] == "Overwrite"
        document["write_mode"] = "Append"
        page.apply_settings(document)
        assert page.run_bar.write_mode() == "Append"
        assert page.run_bar.writeModeButton.toolTip().startswith("Append:")
        _wait(page, qapp)  # applying the settings re-checks the SPEC source on the page's worker
    finally:
        page.run_bar.set_readiness_summary = summary
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_result_is_shown_once_when_it_is_mounted(qapp, tmp_path):
    """Codex testing-fixes review (startup recommendation 2): mounting a result selected it, which rebuilt
    the frame list and redrew through the list's signals, then did both again (287 frame items twice)."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(_native_form(tmp_path, "multigeometry", scans="1"))
        _wait(page, qapp)
        page.run_bar.startButton.click()
        _wait(page, qapp)
        target = page._owner.prepared.request.module.output.target
        page.results.clear()  # a fresh list: the reopened result is new to it
        rebuilds, draws = [], []
        clear, draw = page.frames.clear, page._draw
        page.frames.clear = lambda: (rebuilds.append(1), clear())[1]
        page._draw = lambda *args: (draws.append(1), draw(*args))[1]
        page.open_result(target)
        _wait(page, qapp)
        assert sum(page.results.item(index).data(QtCore.Qt.ItemDataRole.UserRole) == str(target)
                   for index in range(page.results.count())) == 1 and page.frames.count() == 3
        assert (len(rebuilds), len(draws)) == (1, 1)
        page.open_result(target)  # already the current result: shown again, once
        _wait(page, qapp)
        assert (len(rebuilds), len(draws)) == (2, 2)
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_mask_exact_frame_staging_is_unrotated_and_page_shutdown_reaps_worker(qapp, tmp_path):
    from threading import Event
    import fabio
    from xdart.gui.tabs.calibration.mask import MaskDialog
    form = _form(tmp_path, "multigeometry")
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("camera", "x+, z-")  # turned 180° into Stitch's frame
        source = page._source_spec_for_tools()
        cancel = Event()
        cancel.set()
        staging = tmp_path / "mask-source"
        assert MaskDialog._run((source, 1, str(staging), 180), cancel, lambda *args: None) is None
        images = tuple(staging.glob("frame-*/sample_scan1_0001.edf"))  # named after its source image
        assert len(images) == 1
        original = np.fromfile(Path(form.image_dir) / "sample_scan1_0001.raw", dtype="int32").reshape(form.detector_shape)
        np.testing.assert_array_equal(fabio.open(images[0]).data, original)
        page._make_mask()
        dialog = page._authoring_dialogs[-1]
        dialog.begin()
        assert dialog.active()
        until = time.monotonic() + 10
        receipt = page.shutdown()
        while receipt.status is PageCleanup.PENDING and time.monotonic() < until:
            qapp.processEvents()
            time.sleep(.005)
            receipt = page.shutdown()
        assert receipt.status is PageCleanup.CLEAN
        assert not dialog.active()
        assert not page._value("mask_path")
    finally:
        page.shutdown()
        page.deleteLater()
        qapp.processEvents()


def test_directory_mask_picker_retains_the_declared_raw_decoder(qapp, tmp_path):
    from threading import Event
    import fabio
    from xdart.gui.tabs.calibration.mask import MaskDialog
    form = _form(tmp_path, "xu_hist")
    page = StitchPage(empty_host_services(_Status()))
    try:
        _fill_native(page, form)
        page.set_field("source_kind", "Directory")
        page.set_sources((str(tmp_path),))
        page._make_mask()
        dialog = page._authoring_dialogs[-1]
        image = Path(form.image_dir) / "sample_scan1_0001.raw"
        dialog.set_source_path(image)
        cancelled = Event()
        cancelled.set()
        output = tmp_path / "directory-mask-staging"
        assert MaskDialog._run((dialog._source, 0, str(output), 0), cancelled, lambda *args: None) is None
        staged, = output.glob("frame-*/sample_scan1_0001.edf")  # named after its source image
        assert fabio.open(staged).data.shape == (195, 1475)
        np.testing.assert_array_equal(fabio.open(staged).data, np.full((195, 1475), 11))
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def test_changed_original_frame_is_labelled_thumbnail_in_popup(qapp, tmp_path):
    import os
    from tests.core.test_analysis_stitch_auxiliary import _publish
    path, raw, project, _receipt = _publish(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(path)
        _wait(page, qapp)
        original_y = page.curve.listDataItems()[0].yData.copy()
        source = project / "frame.raw"
        state = source.stat()
        (raw + 100).tofile(source)
        os.utime(source, ns=(state.st_atime_ns, state.st_mtime_ns + 1_000_000))
        page._show_raw()
        page.scientific.raw_popup_full.click()
        _wait(page, qapp)
        assert page._raw_frame_view.raw is None
        assert "Thumbnail · raw source changed since processing" in page.scientific.raw_popup_status.text()
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, original_y)
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


@pytest.mark.parametrize("recorded", (True, False))
def test_reopened_result_marks_the_frames_the_check_excluded(qapp, tmp_path, monkeypatch, recorded):
    from xrd_tools.analysis import stitch_operation
    from tests.core.test_frame_screen import test_grouped_scans_are_screened_only_against_themselves
    if not recorded:  # the writer before verdicts were persisted
        monkeypatch.setattr(stitch_operation, "_record_frame_screen", lambda records, verdicts, summary, source: None)
    target = test_grouped_scans_are_screened_only_against_themselves(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(target)
        _wait(page, qapp)
        items = [page.frames.item(i) for i in range(1, page.frames.count())]
        status = page.run_bar.readinessLabel.full_text()
        if recorded:
            assert [item.text() for item in items][-2:] == ["dim-3", "dim-4 · excluded"]
            assert "Frame check: empty, excluded from the result" in items[-1].toolTip()
            assert "Frame check: ok" in items[3].toolTip() and "excluded" not in items[3].text()
            assert "1 dropped frame excluded" in status
        else:
            assert not any("·" in item.text() for item in items)
            assert all("Frame check: not recorded" in item.toolTip() for item in items)
            assert "frame check not recorded" in status
    finally:
        _dispose(page, qapp)


def test_a_gi_result_opens_on_its_cut_and_offers_its_cuts_beside_q_and_two_theta(qapp, tmp_path):
    """A GI stitched record is Int's (maintainer, 2026-09-29): I(q) with Q and 2θ, and its cuts (here
    Qip + Qoop) as the record's other 1-D modes, chosen on the view's plot axis as Int chooses GI axes;
    the result opens on the cut the Axis chose (here none: the first)."""
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xdart.gui.tools.stitch_values import prepare_stitch_tool
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form

    request = prepare_stitch_tool(_gi_form(tmp_path, "multigeometry", StitchGI(
        ("q_ip", "q_oop"), incidence_motor="eta", sample_motors=_SAMPLE))).request
    assert run_stitch_operation(request).terminal.disposition is ModuleDisposition.COMMITTED
    payload = read_analysis_artifact(request.module.output.target)
    cuts = dict(payload.gi)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(request.module.output.target)
        _wait(page, qapp)
        axis = page.scientific.plot_axis
        assert [axis.itemData(index) for index in range(axis.count())] == ["Q", "2theta", "q_ip", "q_oop"]
        assert axis.currentData() == "q_ip"
        for mode in ("q_ip", "q_oop"):
            axis.setCurrentIndex(axis.findData(mode))
            np.testing.assert_array_equal(page.curve.listDataItems()[0].xData, cuts[mode].axes[0][1])
            np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, cuts[mode].intensity)
        axis.setCurrentIndex(axis.findData("Q"))
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, payload.intensity)
        # with Qoop chosen on the Axis, a GI result opens on Qoop
        next(button for button in page._gi_host.findChildren(QtWidgets.QPushButton)
             if button.text() == "Grazing").click()
        page.set_field("unit", "Qoop (Å⁻¹)")
        page.open_result(request.module.output.target)
        _wait(page, qapp)
        assert page.scientific.plot_axis.currentData() == "q_oop"
        np.testing.assert_array_equal(page.curve.listDataItems()[0].yData, cuts["q_oop"].intensity)
        # in Stitch 2D's layout (the mode's, as Int's) the record's cuts stay on offer and shown
        page.run_bar.modeCombo.setCurrentText("Stitch 2D")
        state = page._last_map_state
        assert state.processing_mode == "Int 2D" and state.measurement_mode == "GI"
        assert {"q_ip", "q_oop"} <= {axis.itemData(index) for index in range(axis.count())}
        np.testing.assert_array_equal(state.traces[0].intensity, cuts["q_oop"].intensity)
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


def _published(form):
    request = prepare_stitch_tool(form).request
    result = run_stitch_operation(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    return request.module.output.target, result.payload


def test_background_does_not_show_old_values_when_the_same_output_is_replaced(qapp, tmp_path):
    """Codex's round-2 review F1 reproduction: a background set on a result, the output replaced (another
    polarization) and opened again under the same key: the page shows the new result, not the arrays the
    background was made from. Since 1.2.18 the background stays (LIVE-1218-VIEWER2D-BG), so the new result is
    drawn minus the old one: what changed."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = _native_form(tmp_path, "multigeometry", scans="1")
    path, original = _published(form)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(path)
        _wait(page, qapp)
        page.scientific.background.click()
        assert page._background.phase == "ACTIVE"
        np.testing.assert_allclose(page.curve.listDataItems()[0].yData, 0., atol=1e-12)
        before = dict(page._fit_target(str(path), "peak", current=True).load().key.selection)
        assert before["background_sources"] == ((str(path), original.result_fingerprint),)
        replaced_path, replacement = _published(replace(form, polarization_factor=.75))
        assert replaced_path == path
        assert not np.array_equal(original.intensity, replacement.intensity, equal_nan=True)
        page.open_result(path)
        _wait(page, qapp)
        assert page._background.phase == "ACTIVE"
        target = page._fit_target(str(path), "peak", current=True).load()
        assert target.key.fingerprint == replacement.result_fingerprint
        assert dict(target.key.selection)["background_sources"] == before["background_sources"]
        np.testing.assert_allclose(page.curve.listDataItems()[0].yData,
                                   np.asarray(replacement.intensity, np.float64)
                                   - np.asarray(original.intensity, np.float64), rtol=0, atol=1e-9, equal_nan=True)
    finally:
        page._release_background()
        _dispose(page, qapp)


def test_a_stitch_2d_background_follows_every_map_of_its_grid(qapp, tmp_path):
    """LIVE-1218-VIEWER2D-BG (his words: "In fact this should work in all modes, int 1d, stitch, RSM"): a Stitch 2D
    background set on one map is subtracted from every map of its shape and axes shown after it, whatever the
    selection; a map of another shape is drawn as it is, the button's tip saying why."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    form = replace(_native_form(tmp_path, "multigeometry", scans="1"), mode="2d", npt_1d=41, npt_rad_2d=23,
                   npt_azim_2d=19)
    paths = [_published(replace(form, output_family=name, **options))[0] for name, options in (
        ("a", {}), ("b", {"polarization_factor": .5}), ("c", {"npt_rad_2d": 29}))]
    page = StitchPage(empty_host_services(_Status()))
    try:
        for path in paths:
            page.open_result(path)
            _wait(page, qapp, catalog=True)
        page.run_bar.modeCombo.setCurrentText("Stitch 2D")
        maps = {}
        for path in paths:
            page.browser.set_current_result(str(path), keep_selection=False)
            _wait(page, qapp, catalog=True)
            maps[str(path)] = np.array(page._last_map_state.heavy.cake, dtype=np.float64)
        page.browser.set_current_result(str(paths[0]), keep_selection=False)
        _wait(page, qapp, catalog=True)
        button = page.scientific.background
        button.click()
        assert button.text() == "Clear 2D BG", page.run_bar.readinessLabel.full_text()
        key = page._background.active_key
        for path, expected in ((paths[1], maps[str(paths[1])] - maps[str(paths[0])]),
                               (paths[0], np.zeros_like(maps[str(paths[0])])),
                               (paths[2], maps[str(paths[2])])):
            page.browser.set_current_result(str(path), keep_selection=False)
            for _tick in range(3):
                _wait(page, qapp, catalog=True)
            assert page._background.active_key == key and button.text() == "Clear 2D BG"
            np.testing.assert_allclose(page._last_map_state.heavy.cake, expected, rtol=0, atol=1e-9, equal_nan=True)
        assert "does not fit" in button.toolTip()
        button.click()
        assert button.text() == "Set 2D BG" and page._background.phase == "RELEASED"
    finally:
        _dispose(page, qapp)


def test_a_gi_cut_background_draws_another_cut_as_it_is(qapp, tmp_path):
    """A Stitch background follows a plot-axis change since 1.2.18, so a GI result's other cut (another quantity of
    the same length) must not take it: Set BG on q_ip, then q_oop is drawn as it is, the button's tip saying why;
    back on q_ip it is subtracted again (LIVE-1218-VIEWER2D-BG)."""
    from xrd_tools.integrate.stitch_gi import StitchGI
    from xdart.gui.tools.stitch_values import prepare_stitch_tool
    from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form

    request = prepare_stitch_tool(_gi_form(tmp_path, "multigeometry", StitchGI(
        ("q_ip", "q_oop"), incidence_motor="eta", sample_motors=_SAMPLE))).request
    assert run_stitch_operation(request).terminal.disposition is ModuleDisposition.COMMITTED
    cuts = dict(read_analysis_artifact(request.module.output.target).gi)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(request.module.output.target)
        _wait(page, qapp)
        axis, button = page.scientific.plot_axis, page.scientific.background
        assert axis.currentData() == "q_ip"
        button.click()
        assert button.text() == "Clear 1D BG"
        key = page._background.active_key
        y = lambda: np.asarray(page.curve.listDataItems()[0].yData, dtype=np.float64)  # noqa: E731

        def zeros():
            values = y()
            assert np.isfinite(values).any()
            np.testing.assert_allclose(values[np.isfinite(values)], 0.0, atol=1e-9)
        zeros()
        axis.setCurrentIndex(axis.findData("q_oop"))
        _wait(page, qapp)
        assert page._background.active_key == key and button.text() == "Clear 1D BG"
        np.testing.assert_array_equal(y(), np.asarray(cuts["q_oop"].intensity, dtype=np.float64))
        assert "drawn as it is" in button.toolTip()
        target = page._fit_target(str(request.module.output.target), "peak", current=True)
        snapshot = target.load()
        np.testing.assert_array_equal(snapshot.values, cuts["q_oop"].intensity)
        assert snapshot.key.background == "none"
        assert dict(snapshot.key.selection)["background_sources"] == ()
        assert target.reference is not None
        axis.setCurrentIndex(axis.findData("q_ip"))
        _wait(page, qapp)
        zeros()
    finally:
        _dispose(page, qapp)


def test_clean_shutdown_releases_the_background(qapp, tmp_path):
    """Codex's round-2 review F2 reproduction: a CLEAN shutdown releases the display background."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    path, _payload = _published(_native_form(tmp_path, "multigeometry", scans="1"))
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.open_result(path)
        _wait(page, qapp)
        page.scientific.background.click()
        assert page._background.phase == "ACTIVE" and page._background.active_bytes > 0
        assert page.shutdown().status is PageCleanup.CLEAN
        assert page._background.phase in {"EMPTY", "RELEASED"}
        assert page._background.active_bytes == 0
    finally:
        page._release_background()
        page.shutdown()
        page.deleteLater()


def test_a_pending_result_keeps_its_retry_clickable(qapp, monkeypatch):
    """Codex's RSM stage-1 review F2, on Stitch's page too: Retry sits in the Controls panel's action row, and
    disabling the whole panel while a result's saving or check was pending disabled Retry with the editors.
    The editors lock and the action row does not (``ControlsPanel.set_editors_enabled``): Retry reaches the
    owner."""
    from xdart.gui.tools.stitch_owner import StitchOwnerFinalization, StitchToolOwner
    retried = []
    monkeypatch.setattr(StitchToolOwner, "finalization",
                        property(lambda _owner: StitchOwnerFinalization.CLEANUP_PENDING))
    monkeypatch.setattr(StitchToolOwner, "begin_retry_cleanup", lambda _owner: retried.append(True))
    page = StitchPage(empty_host_services(_Status()))
    try:
        page._sync_actions()
        assert page.retry_button.isEnabled()
        assert not page.preview_button.isEnabled() and not page.advanced_button.isEnabled()
        assert not page._rows["spec_path"].isEnabled()
        page.retry_button.click()
        assert retried == [True]
    finally:
        monkeypatch.undo()
        _dispose(page, qapp)
        qapp.processEvents()


def test_a_refused_advanced_whole_number_holds_run_and_says_why(qapp, tmp_path):
    """The shared whole-number row on Stitch's Advanced integers: a refused text (a Frame step of 0, a
    fractional First frame) is kept as typed and Source's readiness names it, so Run waits; before, Run was
    ready and the run failed on the text. A blank Last frame is all frames."""
    from tests.xdart.tools.test_stitch_native_values import _native_form
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(_native_form(tmp_path, "multigeometry", scans="1"))
        _wait(page, qapp)
        assert page._readiness[0].startswith("Ready") and page._readiness[1]
        page.set_field("frame_step", "0")
        assert page.run_bar.readinessLabel.full_text() == "Needs Frame step: must be at least 1"
        assert not page.run_bar.startButton.isEnabled() and page._rows["frame_step"].editor.text() == "0"
        page.set_field("frame_step", "2")
        page.set_field("frame_start", "1.5")
        assert page.run_bar.readinessLabel.full_text() == "Needs First frame: '1.5' is not a whole number"
        page.set_field("frame_start", "0")
        page.set_field("frame_stop", "")
        _wait(page, qapp)
        assert page._readiness[0].startswith("Ready") and page._readiness[1]
    finally:
        page.shutdown()
        page.deleteLater()
        qapp.processEvents()


def test_the_mask_windows_fields_are_ints_rows_and_a_refused_frame_launches_nothing(qapp, tmp_path):
    """Codex's Stitch/Int reuse audit R3 (AUD-9 stage 2b G6): the mask window's image and frame are Int's
    ``FormRow``s. The image is chosen with the row's 📁 and shown by name, and the frame is a whole number
    from 0: a refused frame is named and nothing launches."""
    import tifffile
    from xdart.gui.tabs.calibration.mask import MaskDialog
    image = tmp_path / "frame_0001.tif"
    tifffile.imwrite(image, np.zeros((4, 5), dtype=np.uint16))
    dialog = MaskDialog(tmp_path)
    try:
        assert dialog._image_row.objectName() == "controlsFormRow" and dialog.choose is dialog._image_row.browse_button
        assert dialog.frame.objectName() == "controlsLineEdit" and dialog.frame.text() == "0"
        dialog.set_source_path(image)
        assert dialog._image_row.current_value() == str(image)
        dialog.frame.setText("-1")
        dialog.begin()
        assert not dialog.active() and dialog.status.text().startswith("Frame: ")
    finally:
        dialog.shutdown()
        dialog.deleteLater()


def test_stitch_opens_the_shared_calibration_window_with_its_context(qapp, tmp_path):
    """AUD-9 stage 2b G6: Stitch's Calibrate opens the shared calibration window (``tabs/calibration``) with
    Stitch's context, from its own Project."""
    from xdart.gui.tabs.calibration.dialog import CalibrationDialog
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.set_field("project_root", str(tmp_path))
        page._calibrate()
        dialog = page._calibration_dialog
        assert type(dialog) is CalibrationDialog and dialog.context.page == "Stitch"
        assert dialog.project_root == tmp_path.resolve() and dialog.windowTitle() == "Stitch calibration"
    finally:
        _dispose(page, qapp)
        qapp.processEvents()


@pytest.mark.parametrize("spelling", ("trailing-separator", "windows-dialog"))
def test_stitch_project_change_moves_only_the_default_save_path(qapp, tmp_path, monkeypatch, spelling):
    """The default processed-data folder follows Project edits across normalized folder spellings; a chosen
    Save Path remains attached to its explicit folder."""
    import ntpath
    import os
    from types import SimpleNamespace

    from xdart.gui.tabs.scattering import controls_editing

    page = StitchPage(empty_host_services(_Status()))
    old, new, later = tmp_path / "old-project", tmp_path / "new-project", tmp_path / "later-project"
    try:
        page.set_field("project_root", str(old))
        old_default = str(old / "xdart_processed_data")
        if spelling == "trailing-separator":
            old_default += os.sep
        else:
            monkeypatch.setattr(controls_editing, "os", SimpleNamespace(path=ntpath))
            old_default = old_default.replace(os.sep, "\\").upper()
        page.set_field("output_path", old_default)
        page.set_field("project_root", str(new))
        assert page._value("output_path") == str(new / "xdart_processed_data")

        chosen = str(new / "chosen-output")
        page.set_field("output_path", chosen)
        page.set_field("project_root", str(later))
        assert page._value("output_path") == chosen
    finally:
        _dispose(page, qapp)
        qapp.processEvents()
