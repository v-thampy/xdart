"""Grazing incidence on the Stitch page, set as Int sets it in the Experiment section (maintainer,
2026-09-29): Int's own rows (Standard|Grazing, the incidence motor, the Manual angle, '…' for the
orientation), with Stitch's default order; Grazing's Axis adds Qip and Qoop, each writing I(q) and both
cuts; the tilt motor (chi, gonchi, else Manual) is in Advanced."""
from pathlib import Path
import time

import pytest
from pyqtgraph.Qt import QtWidgets

from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import PageCleanup
from xdart.gui.tabs.scattering.controls_inventory import GI_MOTOR, GI_THETA, GI_TILT
from xdart.gui.tabs.stitch.page import StitchPage
from xdart.gui.tabs.stitch.settings import apply_page_settings, page_settings
from xdart.gui.widgets.controls_panel import FormRow
from xrd_tools.integrate.stitch_gi import StitchGI
from tests.xdart.pages.test_stitch_page import _Status, _wait, qapp  # noqa: F401  (the Qt application)
from tests.xdart.tools.test_stitch_native_gi import _SAMPLE, _gi_form

#: The fixture scan's real motors (#O), in order.
_MOTORS = ("del", "nu", "eta", "mu", "chi", "phi")


def _page(tmp_path, backend, gi=None):
    page = StitchPage(empty_host_services(_Status()))
    page.load_form(_gi_form(tmp_path, backend, gi))
    return page


def _row(page, path):
    rows = [row for row in page._gi_host.findChildren(FormRow) if row._path == path and row.isVisibleTo(page._gi_host)]
    return rows[0] if rows else None


def _click(page, label):
    button = next(button for button in page._gi_host.findChildren(QtWidgets.QPushButton)
                  if button.text() == label and button.isVisibleTo(page._gi_host))
    button.click()


def _close(page, qapp):
    until = time.monotonic() + 10
    receipt = page.shutdown()
    while receipt.status is PageCleanup.PENDING and time.monotonic() < until:
        qapp.processEvents()
        time.sleep(.005)
        receipt = page.shutdown()
    assert receipt.status is PageCleanup.CLEAN, receipt.detail
    page.deleteLater()
    qapp.processEvents()


def _axes(page):
    editor = page._rows["unit"].editor
    return [editor.itemText(index) for index in range(editor.count())]


def _choose(qapp, row, text):
    """A combo choice as the user makes it: FormRow commits on the next turn."""
    row.editor.setCurrentText(text)
    row.editor.textActivated.emit(text)
    qapp.processEvents()


def test_grazing_shows_ints_rows_with_the_scans_motors_and_eta_first(qapp, tmp_path):
    page = _page(tmp_path, "multigeometry")
    try:
        assert page.build_form().gi is None and _row(page, GI_MOTOR) is None
        assert all(row.isHidden() for row in page._gi_rows) and _axes(page) == ["Q (Å⁻¹)", "2θ (°)"]
        _click(page, "Grazing")
        motor = _row(page, GI_MOTOR).editor
        assert [motor.itemText(index) for index in range(motor.count())] == ["Manual", *_MOTORS]
        assert motor.currentText() == "eta"  # Stitch's order: eta, gonth, halpha, …
        assert _row(page, GI_THETA) is None  # a motor gives the angle
        assert any(button.isVisibleTo(page._gi_host)  # '…': Orientation
                   for button in page._gi_host.findChildren(QtWidgets.QToolButton, "controlsMoreButton"))
        assert GI_TILT not in {row._path for row in page._gi_host.findChildren(FormRow)}  # the tilt is in Advanced
        tilt, chi = page._tilt_rows
        assert [tilt.editor.itemText(index) for index in range(tilt.editor.count())] == ["Manual", *_MOTORS]
        assert tilt.editor.currentText() == "chi" and chi.isHidden()  # Stitch's tilt order: chi, gonchi, …
        # Int's Grazing axes (maintainer, 2026-09-30: "in general 1d and 2d should be like int 1d and 2d"): Grazing
        # is a GI run whichever axis, each writing I(q) and both cuts ("it will be good to save both by default
        # along with I(q)", 2026-09-29) and opening on the one chosen; the GI ranges show in Grazing
        assert _axes(page) == ["Q", "Qip", "Qoop"] and page._value("unit") == "Q"
        # both backends read psic's circles: the incidence as eta, the tilt as chi, and mu and phi
        both = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_motors=_SAMPLE)
        assert page.build_form().gi == both and page.build_form().unit == "q_A^-1"
        # Int's fixed statuses (a longer one widened the panel)
        assert page._gi_card.status.text() == page.controls.experiment_card.status.text() == "grazing"
        _wait(page, qapp)
        readiness = page.run_bar.readinessLabel.full_text()
        summary, _, _warning = readiness.partition(" · Calibration does not record a camera")
        assert summary.endswith(" · grazing Q")
        assert not any(row.isHidden() for row in page._gi_rows)
        for axis in ("Qip", "Qoop"):
            page.set_field("unit", axis)
            assert page.build_form().gi == both and page.build_form().unit == "q_A^-1"
        page.set_field("unit", "Qip (Å⁻¹)")  # settings saved before Int's names
        assert page._value("unit") == "Qip"
        _click(page, "Standard")
        assert page.build_form().gi is None and all(row.isHidden() for row in page._gi_rows)
        assert _axes(page) == ["Q (Å⁻¹)", "2θ (°)"] and page._value("unit") == "Q (Å⁻¹)"
        assert page._gi_card.status.text() == page.controls.experiment_card.status.text() == "standard"
    finally:
        _close(page, qapp)


def test_grazing_keeps_the_controls_width_as_ints(qapp, tmp_path):
    """Maintainer, 2026-09-30: "when grazing is toggled, the horizontal size of the right control panel changes
    and expands ... this was also fixed in int 2d". Measured: the long status ("grazing · choose Qip or Qoop as
    the Axis") raised the panel's minimum width from 288 to 434 px; Int's fixed "grazing" keeps it."""
    page = _page(tmp_path, "multigeometry")
    try:
        page.resize(1488, 1080)
        page.show()
        _wait(page, qapp)
        qapp.processEvents()
        standard = page.controls.minimumSizeHint().width()
        standard_sizes = page.splitter.sizes()
        _click(page, "Grazing")
        qapp.processEvents()
        assert page.controls.minimumSizeHint().width() == standard
        assert page.splitter.sizes()[-1] <= standard_sizes[-1]  # toggling must not widen Controls
        assert page.controls.experiment_title == "Configuration"  # Int's title (workspace_shell)
        # Int's shared column floor; populated controls govern realized pixels.
        from xdart.gui.tabs.scattering.workspace_shell import ScatteringWorkspaceShell
        shell = ScatteringWorkspaceShell()
        try:
            assert page.splitter.widget(0).minimumWidth() == shell.splitter.widget(0).minimumWidth() == 255
            shell.resize(1488, 1080)
            shell.show()
            qapp.processEvents()
            _click(page, "Standard")
            qapp.processEvents()
            assert page.splitter.sizes()[-1] <= standard_sizes[-1]
            assert page.controls.minimumSizeHint().width() == standard
        finally:
            shell.close()
            shell.deleteLater()
    finally:
        page.close()
        _close(page, qapp)


@pytest.mark.parametrize("axis", ["Qoop", "Qip"])
def test_a_manual_angle_axis_and_ranges_reach_the_form_and_round_trip(qapp, tmp_path, axis):
    cuts = ("q_ip", "q_oop")  # either GI axis writes both cuts
    page = _page(tmp_path, "multigeometry")
    other = None
    try:
        _click(page, "Grazing")
        motor = _row(page, GI_MOTOR).editor
        motor.setCurrentText("Manual")
        motor.textActivated.emit("Manual")  # the user's choice; the row commits it next turn
        qapp.processEvents()
        angle = _row(page, GI_THETA).editor
        angle.setText("0.3")
        angle.editingFinished.emit()
        page.set_field("unit", axis)
        page.set_field("gi_ip_auto", False)
        page.set_field("gi_ip_min", -1.)
        page.set_field("gi_ip_max", 1.5)
        tilt, chi = page._tilt_rows  # Advanced: a Manual tilt takes Int's one tilt angle for every frame
        _choose(qapp, tilt, "Manual")
        assert not chi.isHidden()
        chi.editor.setText("-0.5")
        chi.editor.editingFinished.emit()
        expected = StitchGI(cuts, incident_angle_deg=.3, tilt_angle_deg=-.5, sample_motors=_SAMPLE, ip_range=(-1., 1.5))
        assert page.build_form().gi == expected
        (tmp_path / "other").mkdir()
        other = StitchPage(empty_host_services(_Status()))
        other.load_form(_gi_form(tmp_path / "other", "multigeometry", None))
        apply_page_settings(other, page_settings(page))
        assert other.build_form().gi == expected
        other.load_form(page.build_form())  # a prepared form restores it too
        assert other.build_form().gi == expected and _row(other, GI_THETA).editor.text() == "0.3"
        assert other._value("unit") == axis and other._tilt_rows[1].editor.text() == "-0.5"
        older = page_settings(page)  # legacy Manual χ of 89.5 at the current orientation
        older["gi"] = {**{k: v for k, v in older["gi"].items() if k != "tilt_angle"}, "tilt_chi": "89.5"}
        apply_page_settings(other, older)
        assert other._gi["tilt_angle"] == "-0.5"  # the same surface as Int's tilt angle
    finally:
        _close(page, qapp)
        if other is not None:
            _close(other, qapp)


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
@pytest.mark.parametrize("recorded", (True, False))
def test_both_backends_read_the_geometrys_sample_circles_or_say_one_reads_zero(qapp, tmp_path, recorded, backend):
    """The page binds the Geometry's circles; Preview (on the worker) reads a circle no scan records
    as 0 and says so (Codex audit G-F2: the page reads no scan's table)."""
    from xdart.gui.tools.stitch_values import prepare_stitch_tool
    page = _page(tmp_path, backend)
    try:
        if not recorded:  # a scan whose header has no phi
            spec = Path(page._source_paths[0])
            spec.write_text(spec.read_text().replace("  phi", "").replace(" -1.7", ""))
            page.set_sources((str(spec),))
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        gi = page.build_form().gi
        assert gi.incidence_motor == "eta" and gi.tilt_motor == "chi" and gi.sample_motors == _SAMPLE
        prepared = prepare_stitch_tool(page.build_form())
        expected = _SAMPLE if recorded else (("mu", "mu"), ("phi", None))
        assert all(request.plan.gi.sample_motors == expected for request in prepared.requests)
        said = [item for item in prepared.warnings if "read as 0" in item]
        assert said == ([] if recorded else ["Grazing: no selected scan records phi; read as 0"])
    finally:
        _close(page, qapp)


def _two_files(tmp_path, backend, drop=()):
    """The GI fixture's SPEC file and a second one; ``drop`` removes (name, value) motors from the
    first file's header."""
    page = _page(tmp_path, backend)
    path = Path(page._source_paths[0])
    other = path.with_name("other")
    other.write_text(path.read_text())
    text = path.read_text()
    for name, value in drop:
        text = text.replace("  " + name, "").replace(" " + value, "")
    path.write_text(text)
    page.set_sources((str(path), str(other)))
    page.set_field("image_stem", "sample_scan{scan}_")
    # both files name the same images, so Int's automatic names would collide: name the outputs
    page.set_field("output_family", "first; second")
    return page


def _status(page):
    return " ".join(label.text() for label in page._gi_host.findChildren(QtWidgets.QLabel)
                    if label.isVisibleTo(page._gi_host))


@pytest.mark.parametrize("dropped", [(), (("phi", "-1.7"),), "both"])
def test_a_sample_circle_is_decided_by_each_outputs_own_scans(qapp, tmp_path, dropped):
    """Codex review F3, as the maintainer's C2 (2026-12-01: "Per output") changed it: each output's own scans decide
    its sample circles, outputs being independent results. Recorded by every scan: bound (and each scan's own value
    frozen); by none: read as 0, said once; by only one output's scans: that output reads it as 0, said for it, and the
    other binds it. Inside one output, a circle only some of its scans record is still refused, naming a scan without
    it. Preview decides, not the page (Codex audit G-F2)."""
    from xdart.gui.tools.stitch_values import StitchToolPreflightRefused, prepare_stitch_tool
    from xrd_tools.analysis.stitch_native_values import resolve_stitch_gi
    page = _two_files(tmp_path, "xu_hist", (("phi", "-1.7"),) if dropped == "both" else dropped)
    try:
        if dropped == "both":  # neither file records phi
            other = Path(page._source_paths[1])
            other.write_text(other.read_text().replace("  phi", "").replace(" -1.7", ""))
            page.set_field("image_stem", "sample_scan{scan}_")
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        assert page.build_form().gi.sample_motors == _SAMPLE  # the page binds the Geometry's names
        if dropped == (("phi", "-1.7"),):  # the first output's scans do not record phi; the second's do
            prepared = prepare_stitch_tool(page.build_form())
            first, second = prepared.requests
            assert dict(first.plan.gi.sample_motors)["phi"] is None and second.plan.gi.sample_motors == _SAMPLE
            assert "Grazing: no scan of first records phi; read as 0" in prepared.warnings
            with pytest.raises(StitchToolPreflightRefused) as refused:  # one output of both files' scans
                resolve_stitch_gi(page.build_form().gi, ((page._source_paths[0], "1", {"mu", "chi"}),
                                                         (page._source_paths[1], "1", {"mu", "chi", "phi"})))
            assert refused.value.code == "GI_SAMPLE_CIRCLE_MIXED"
            assert f"phi (phi) is recorded by some selected scans and not others, not by {page._source_paths[0]}" in str(refused.value)
            return
        prepared = prepare_stitch_tool(page.build_form())
        if dropped == "both":
            assert all(dict(request.plan.gi.sample_motors)["phi"] is None for request in prepared.requests)
            assert "Grazing: no selected scan records phi; read as 0" in prepared.warnings
            return
        assert all(request.plan.gi.sample_motors == _SAMPLE for request in prepared.requests)
        bound = [{name: value for name, _occurrence, value in item.values}
                 for request in prepared.requests for item in request.manifest.contributions]
        assert len(bound) == 4 and all(item["chi"] == 90. and item["phi"] == -1.7 for item in bound)
    finally:
        _close(page, qapp)


def test_two_corrected_outputs_at_their_own_incidence_prepare_as_each_alone(qapp, tmp_path):
    """C2 with 1.2.25's GI corrections (1.2.26 release review): a queue of two outputs, the second's scans at another
    incidence, the corrections on. Each output prepared at its turn has the GI plan and the per-frame sample-circle and
    incidence values it has when prepared alone: the per-output plan cache shares nothing between them."""
    from xdart.gui.tools import gi_correction_values as gv
    from xrd_tools.analysis.stitch_values import plan_stitch_tool, prepare_stitch_tool
    page = _two_files(tmp_path, "xu_hist")
    try:
        first, other = (Path(value) for value in page._source_paths)
        other.write_text(other.read_text().replace(" 0.3 0 90 -1.7", " 0.5 0 90 -1.7"))  # its eta (incidence)
        page.set_field("image_stem", "sample_scan{scan}_")
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        for key, value in (("film_kind", gv.TYPED), ("film_delta", "15.1052745"), ("film_beta", "1.90960441"),
                           ("typed_energy", ""), ("footprint", "Unbounded"), ("fresnel", True)):
            _set_row(page._gi_corrections.rows[key], value)
        form = page.build_form()
        assert form.gi.corrections is not None
        queued = [prepare_stitch_tool(form, planned_output=output).requests[0]
                  for output in plan_stitch_tool(form).outputs]

        def bound(request):
            return [tuple(sorted((name, value) for name, _occurrence, value in item.values))
                    for item in request.manifest.contributions]

        alone = []
        for path, family in ((first, "first"), (other, "second")):
            page.set_sources((str(path),))
            page.set_field("image_stem", "sample_scan{scan}_")
            page.set_field("output_family", family)
            alone.append(prepare_stitch_tool(page.build_form()).requests[0])
        assert len(queued) == 2 and bound(queued[0]) != bound(queued[1]), [bound(value) for value in queued]
        for turn, single in zip(queued, alone):
            assert turn.plan.gi == single.plan.gi
            assert bound(turn) == bound(single)
    finally:
        _close(page, qapp)


def test_two_corrected_stitch_outputs_save_the_same_science_in_a_queue_or_alone(qapp, tmp_path):
    """Two incidences and active corrections reach identical persisted science through each Run path."""
    import json

    import numpy as np

    from xdart.gui.tools import gi_correction_values as gv
    from xrd_tools.io.analysis_artifact import read_analysis_artifact
    from xrd_tools.io.output_path import resolve_finite_output_target

    page = _two_files(tmp_path, "xu_hist")
    try:
        first, second = (Path(value) for value in page._source_paths)
        second.write_text(second.read_text().replace(" 0.3 0 90 -1.7", " 0.5 0 90 -1.7"))
        page.set_field("image_stem", "sample_scan{scan}_")
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        for key, value in (("film_kind", gv.TYPED), ("film_delta", "15.1052745"), ("film_beta", "1.90960441"),
                           ("typed_energy", ""), ("footprint", "Unbounded"), ("fresnel", True)):
            _set_row(page._gi_corrections.rows[key], value)
        gi = page.build_form().gi
        assert gi.incidence_motor == "eta" and gi.corrections is not None

        def saved(folder, family):
            target = resolve_finite_output_target(folder, family, operation_token="stitch-1d")
            assert target.is_file(), page.run_bar.readinessLabel.full_text()
            return read_analysis_artifact(target)

        queued_folder = tmp_path / "queued"
        page.set_field("output_path", str(queued_folder))
        _wait(page, qapp)
        page.begin_run()
        _wait(page, qapp)
        families = ("first", "second")
        queued = [saved(queued_folder, family) for family in families]
        assert [tuple(mode for mode, _projection in record.gi) for record in queued] == [gi.cuts, gi.cuts]
        assert not np.array_equal(queued[0].intensity, queued[1].intensity, equal_nan=True)

        for source, family, expected in zip((first, second), families, queued, strict=True):
            page.set_sources((str(source),))
            page.set_field("image_stem", "sample_scan{scan}_")
            page.set_field("output_family", family)
            alone_folder = tmp_path / f"alone-{family}"
            page.set_field("output_path", str(alone_folder))
            _wait(page, qapp)
            assert page.build_form().gi == gi
            page.begin_run()
            _wait(page, qapp)
            actual = saved(alone_folder, family)
            np.testing.assert_array_equal(actual.axis("q"), expected.axis("q"))
            for array in ("intensity", "coverage", "normalization"):
                np.testing.assert_array_equal(getattr(actual, array), getattr(expected, array))
            for (mode, actual_cut), (expected_mode, expected_cut) in zip(actual.gi, expected.gi, strict=True):
                assert mode == expected_mode
                assert actual_cut.result_fingerprint == expected_cut.result_fingerprint
            assert actual.contributing_frames == expected.contributing_frames
            actual_gi = json.loads(actual.provenance_json)["plan"]["gi"]
            expected_gi = json.loads(expected.provenance_json)["plan"]["gi"]
            assert actual_gi == expected_gi and actual_gi["corrections_digest"] == gi.corrections.digest()
    finally:
        _close(page, qapp)


def test_unrecorded_circle_drops_its_zero_and_sense_for_only_that_output(qapp, tmp_path):
    from dataclasses import replace

    from xdart.gui.tools.stitch_values import prepare_stitch_tool

    page = _two_files(tmp_path, "xu_hist", (("phi", "-1.7"),))
    try:
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        form = page.build_form()
        gi = replace(form.gi, motor_zeros=(("phi", 0.2),), reversed_motors=("phi",))
        first, second = prepare_stitch_tool(replace(form, gi=gi)).requests
        assert dict(first.plan.gi.sample_motors)["phi"] is None
        assert first.plan.gi.motor_zeros == first.plan.gi.reversed_motors == ()
        assert second.plan.gi.motor_zeros == (("phi", 0.2),)
        assert second.plan.gi.reversed_motors == ("phi",)
    finally:
        _close(page, qapp)


def test_the_gi_axes_keep_the_typed_q_range_and_only_2theta_resets_it(qapp, tmp_path):
    """Every GI axis bins I(q) too, so moving among Q, Qip, Qoop and Qip + Qoop keeps a typed Q range;
    2θ changes the unit and resets it, as before."""
    page = _page(tmp_path, "multigeometry")
    try:
        _click(page, "Grazing")
        page.set_field("radial_auto", False)
        page.set_field("q_min", 1.)
        page.set_field("q_max", 3.)
        for axis in ("Qip (Å⁻¹)", "Qoop (Å⁻¹)", "Q (Å⁻¹)", "Qip (Å⁻¹)"):
            page.set_field("unit", axis)
            assert page.build_form().q_range == (1., 3.)
        _click(page, "Standard")  # the GI axis becomes Q: the same unit, the same range
        assert page._value("unit") == "Q (Å⁻¹)" and page.build_form().q_range == (1., 3.)
        page.set_field("unit", "2θ (°)")
        assert page.build_form().q_range == (0., 90.)
    finally:
        _close(page, qapp)


def _mu_per_point(spec, values=(.5, 1.5)):
    """Move mu from the scans' #O/#P headers to a per-point #L column with ``values``."""
    lines, rows = [], None
    for line in spec.read_text().splitlines():
        if line.startswith("#O0"):
            line = line.replace("  mu", "")
        elif line.startswith("#P0"):  # the header order is del nu eta mu chi phi: drop mu's 0
            parts = line.split()
            line = " ".join(parts[:4] + parts[5:])
        elif line.startswith("#N "):
            line = f"#N {int(line.split()[1]) + 1}"
        elif line.startswith("#L"):
            line, rows = line + "  mu", 0
        elif rows is not None and line.strip() and not line.startswith("#"):
            line, rows = f"{line} {values[rows]}", rows + 1
        else:
            rows = None
        lines.append(line)
    spec.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_sample_circle_recorded_per_point_is_bound_not_read_as_zero(qapp, tmp_path, backend):
    """Codex re-review R2-F2: a circle a scan records only per point (an #L column, not #O/#P) is
    recorded: it is bound, each frame's own value reaches the plan, and nothing says it reads 0."""
    from xdart.gui.tools.stitch_values import prepare_stitch_tool
    page = _page(tmp_path, backend)
    try:
        spec = Path(page._source_paths[0])
        _mu_per_point(spec)
        page.set_sources((str(spec),))
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        prepared = prepare_stitch_tool(page.build_form())
        assert all(dict(request.plan.gi.sample_motors)["mu"] == "mu" for request in prepared.requests)
        assert not any("read as 0" in item for item in prepared.warnings)
        bound = [{name: value for name, _occurrence, value in item.values}
                 for request in prepared.requests for item in request.manifest.contributions]
        assert [item["mu"] for item in bound] == [.5, 1.5]
    finally:
        _close(page, qapp)


def test_an_edit_reads_no_scan_table_and_lists_no_image_folder(qapp, tmp_path, monkeypatch):
    """Codex audit G-F2: the page's edits (drafts and commits, Grazing on, every scan, the form) read
    no SPEC data table and list no image folder; Preview does that on the worker. The page's source
    reads are the first scan's header (the incidence and tilt choices) and the selected scans' point
    counts (the frames, as Int's; maintainer, 2026-09-30), on a committed source or scan edit only."""
    import xrd_tools.io.image as image
    import xrd_tools.io.spec as spec_io
    from xdart.gui.tabs.stitch import page as page_module
    from xrd_tools.analysis import stitch_sources
    calls = []
    for module, name in ((spec_io, "read_spec_scan_columns"), (spec_io, "list_spec_scans"),
                         (image, "find_image_files"), (spec_io, "read_spec_scan_motor_names"),
                         (spec_io, "count_spec_scan_points")):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *args, real=real, name=name, **kwargs:
                            (calls.append(name), real(*args, **kwargs))[1])
    page_module._spec_motor_names.cache_clear()
    stitch_sources._spec_frame_counts.cache_clear()
    page = _page(tmp_path, "multigeometry")
    try:
        _click(page, "Grazing")
        assert page._gi_catalog == _MOTORS
        page.set_field("image_stem", "sample_scan{scan}_")  # a committed source edit may refresh its headers
        calls.clear()
        page_module._spec_motor_names.cache_clear()  # a warm cache would hide a read on a draft
        stitch_sources._spec_frame_counts.cache_clear()
        page._rows["scan"].draftChanged.emit(("Stitch", "scan"), "1, 2")  # a draft: no read
        page.set_field("unit", "Qip (Å⁻¹)")
        page.build_form()
        assert calls == []
        page.set_field("scan_mode", "Stitch All")  # a commit: the first scan's header, nothing else
        page.build_form()
        assert sorted(calls) == ["count_spec_scan_points", "read_spec_scan_motor_names"]
        assert page._gi_catalog == _MOTORS
        assert page._rows["output_family"].editor.placeholderText() == "auto · as Int names the scan's images, with _gi"
    finally:
        _close(page, qapp)


def test_append_commits_a_manual_angle_being_typed_before_it_skips(qapp, tmp_path):
    """Codex testing-fixes review F1: after Preview found the output already stitched, a manual incidence
    angle typed without Return (a click on Run leaves the focus in the field on macOS) was ignored:
    Append reused Preview's check and skipped. The typing is committed first, so the Run checks again."""
    from PySide6.QtTest import QTest
    from tests.xdart.pages.test_stitch_page import _wait
    page = _page(tmp_path, "multigeometry", StitchGI(("q_ip", "q_oop"), incident_angle_deg=.3))
    try:
        page.show()
        qapp.processEvents()
        page.begin_run()
        _wait(page, qapp)
        page.begin_preview()
        _wait(page, qapp)
        assert page._owner.prepared.unchanged == (0,)
        page.preview_dialog.close()
        page.activateWindow()
        qapp.processEvents()
        angle = _row(page, GI_THETA).editor
        angle.setFocus()
        qapp.processEvents()
        angle.selectAll()
        QTest.keyClicks(angle, "0.6")
        assert QtWidgets.QApplication.focusWidget() is angle
        page.begin_run()
        _wait(page, qapp)
        assert page.build_form().gi.incident_angle_deg == .6
        assert page.run_bar.readinessLabel.full_text().startswith("Complete · "), (
            page.run_bar.readinessLabel.full_text())
    finally:
        _close(page, qapp)


def test_a_geometry_edit_leaves_the_gi_card_and_a_rebuild_makes_no_window(qapp, tmp_path, monkeypatch):
    """Maintainer, 2026-09-29: typing in the calibration window's Diffractometer panel, or Read metadata,
    closed that window (macOS). Each geometry edit rebuilt the page's GI card: the old one deleted and a
    new one created with no parent, a top-level window until laid out. The card shows nothing of the
    geometry, so a geometry edit leaves it; a rebuild makes the card inside its host."""
    from xdart.gui.widgets.controls_panel import SubsectionCard
    parents = []
    born = SubsectionCard.__init__

    def recording(card, *args, **kwargs):
        born(card, *args, **kwargs)
        parents.append(card.parent())

    monkeypatch.setattr(SubsectionCard, "__init__", recording)
    page = _page(tmp_path, "multigeometry")
    try:
        _click(page, "Grazing")
        _wait(page, qapp)
        page._calibrate()
        dialog = page._calibration_dialog
        until = time.monotonic() + 10
        while dialog.active() and time.monotonic() < until:
            qapp.processEvents()
            time.sleep(.005)
        assert not dialog.active()
        qapp.processEvents()
        card, parents[:] = page._gi_card, []
        for circle, text in (("del", "2.3"), ("nu", "-0.5")):
            dialog.geometry_editor.zero_edit(circle).setText(text)
        dialog.geometry_editor.set_value(dialog.geometry_editor.value())  # as Read metadata sets it
        qapp.processEvents()
        assert page._gi_card is card and parents == []
        button = next(button for button in page._gi_host.findChildren(QtWidgets.QPushButton)
                      if button.text() == "Standard" and button.isVisibleTo(page._gi_host))
        until = time.monotonic() + 10
        while not button.isEnabled() and time.monotonic() < until:
            qapp.processEvents()
            time.sleep(.005)
        assert button.isEnabled()
        _click(page, "Standard")  # a rebuild: the card is born in its host
        assert not page._gi["enabled"] and page._gi_card is not card
        assert parents and all(parent is page._gi_host for parent in parents)
    finally:
        if page._calibration_dialog is not None:
            page._calibration_dialog.close()
        _close(page, qapp)


def test_the_diffractometer_panels_sample_zeros_reach_grazing_incidence(qapp, tmp_path):
    """Deferred item 7: the Diffractometer panel's zero beside each sample circle (blank: 0) is
    subtracted from its motor's reading wherever grazing incidence reads it."""
    from xrd_tools.session.instrument import InstrumentGeometry
    from xdart.gui.widgets.geometry_editor import GeometryEditor
    editor = GeometryEditor()
    try:
        for circle in ("mu", "eta", "chi", "phi", "del", "nu"):
            assert editor.zero_edit(circle).placeholderText() == "0"
        editor.zero_edit("eta").setText("0.5")
        assert editor.value().zero("eta") == 0.5 and editor.value().zero("phi") is None
    finally:
        editor.deleteLater()
    page = _page(tmp_path, "multigeometry")
    try:
        geometry = page._instrument()
        page._set_instrument(InstrumentGeometry(geometry.geometry, geometry.motors, geometry.plane,
                                                (("eta", 0.5), ("phi", -1.0))))
        _click(page, "Grazing")
        page.set_field("unit", "Qip (Å⁻¹)")
        gi = page.build_form().gi
        assert dict(gi.motor_zeros) == {"eta": 0.5, "phi": -1.0} and gi.reversed_motors == ()
        # and its senses (maintainer, 2026-09-30): a circle turning opposite to psic's turns the sample back
        page._set_instrument(InstrumentGeometry(geometry.geometry, geometry.motors, geometry.plane,
                                                (("eta", 0.5), ("phi", -1.0)), ("phi", "nu")))
        assert page.build_form().gi.reversed_motors == ("phi",)  # nu is no motor grazing incidence reads
    finally:
        _close(page, qapp)


def _set_row(row, value):
    """Edit one shared row as a user does (Int's editor tests' way: the editor's own signal)."""
    from pyqtgraph.Qt import QtTest
    app = QtWidgets.QApplication.instance()
    if isinstance(value, bool):
        if row.editor.isChecked() != value:
            row.editor.click()
    elif row.editor.metaObject().className().endswith("ComboBox"):
        index = row.editor.findData(value) if row._choice_labels else row.editor.findText(value)
        assert index >= 0, value
        row.editor.setCurrentIndex(index)
        row.editor.textActivated.emit(row.editor.itemText(index))
        app.processEvents()
    else:
        row.editor.setFocus()
        row.editor.selectAll()
        QtTest.QTest.keyClicks(row.editor, value)
        row.editor.editingFinished.emit()
    app.processEvents()


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_t1_stitch_mounts_int_s_gi_corrections_group_in_grazing_and_its_spec_reaches_the_plan(tmp_path, qapp,
                                                                                           backend):
    """F (GI-CORRECTIONS-1222 T1, the GUI half): Stitch's Advanced mounts Int's GI corrections group (the shared
    owner and its declaration's rows, each with its tooltip; Int's specular check is not offered), shown only in
    Grazing; real edits commit as they are made: the page's GI value, the form and the prepared plan carry the spec,
    and the Grazing row's summary says it; an incomplete row makes Run wait with its reason (the readiness line, the
    form refused), never a stale spec; reopening the form restores the rows."""
    from xdart.gui.tabs.scattering.advanced_editor import GICorrectionsGroup
    from xdart.gui.tools import gi_correction_values as gv
    from xdart.gui.tools.stitch_values import prepare_stitch_tool
    page = _page(tmp_path, backend)
    try:
        group = page._gi_corrections
        assert type(group) is GICorrectionsGroup and set(group.rows) == set(gv.GI_KEYS) - {"specular_check"}
        assert all(row._purpose_tooltip == gv.TIPS[key] for key, row in group.rows.items())
        assert not group.card.isVisibleTo(page.advanced)
        _click(page, "Grazing")
        assert group.card.isVisibleTo(page.advanced)
        for key, value in (("film_kind", gv.TYPED), ("film_delta", "15.1052745"), ("film_beta", "1.90960441"),
                           ("typed_energy", ""), ("footprint", "Unbounded"), ("fresnel", True)):
            _set_row(group.rows[key], value)
        expected = gv.gi_spec_from_values(group.current())
        assert expected.fresnel and expected.footprint.model == "unbounded"
        assert page._gi_value().corrections == expected.effective()
        form = page.build_form()
        assert form.gi.corrections == expected.effective()
        request = prepare_stitch_tool(form).requests[0]
        assert request.plan.gi.corrections == expected.effective()
        summary = _row(page, ("GI", "corrections_summary"))
        assert summary is not None and summary.current_value() == gv.gi_summary(expected.effective())[0]
        # an incomplete row: Run waits with the row's reason (readiness and the form), never on a stale spec
        _set_row(group.rows["film_kind"], gv.FORMULA)
        reason = group.card.status.text()
        assert reason and reason in page._readiness[0] and not page._run_ready
        with pytest.raises(ValueError, match="Complete the GI corrections"):
            page.build_form()
        _set_row(group.rows["film_kind"], gv.TYPED)
        assert not page._gi_corrections_error and page._gi_value().corrections == expected.effective()
        # reopening the form restores the rows
        page.load_form(form)
        restored = gv.gi_spec_from_values(page._gi_corrections.current())
        assert restored.effective() == expected.effective()
        _click(page, "Standard")
        assert not group.card.isVisibleTo(page.advanced) and page._gi_value() is None
    finally:
        page.shutdown()
        page.deleteLater()
        qapp.processEvents()


def test_stitch_can_turn_off_its_last_gi_correction(qapp, tmp_path):
    page = _page(tmp_path, "multigeometry")
    try:
        _click(page, "Grazing")
        footprint = page._gi_corrections.rows["footprint"]
        _set_row(footprint, "Unbounded")
        assert page.build_form().gi.corrections.footprint.model == "unbounded"
        _set_row(footprint, "Off")
        assert page.build_form().gi.corrections is None
        assert "complete GI corrections" not in page.run_bar.readinessLabel.full_text()
    finally:
        _close(page, qapp)


def test_t1_stitch_settings_keep_the_gi_corrections_and_the_page_shuts_down_with_them_on(tmp_path, qapp):
    """F (T1): with a corrections spec applied, Stitch's settings document is JSON and keeps the spec in its own
    schema; a fresh page restored from it shows the same spec in the shared group and its GI value; both pages shut
    down cleanly with Grazing and the corrections on."""
    import json
    from xdart.gui.tools import gi_correction_values as gv
    page = _page(tmp_path, "multigeometry")
    other = None
    try:
        _click(page, "Grazing")
        group = page._gi_corrections
        for key, value in (("film_kind", gv.TYPED), ("film_delta", "15.1052745"), ("film_beta", "1.90960441"),
                           ("footprint", "Unbounded"), ("absorption", True)):
            _set_row(group.rows[key], value)
        spec = page._gi_corrections_spec
        assert spec is not None and spec.absorption
        document = json.loads(json.dumps(page_settings(page)))
        assert document["gi_corrections"] == spec.to_dict()
        other = StitchPage(empty_host_services(_Status()))
        apply_page_settings(other, document)
        assert other._gi_corrections_spec == spec
        assert gv.gi_spec_from_values(other._gi_corrections.current()).effective() == spec.effective()
        assert other._gi["enabled"] and other._gi_value().corrections == spec.effective()
    finally:
        for value in (page, other):
            if value is not None:
                assert value.shutdown().status is PageCleanup.CLEAN
                value.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_t1_stitch_s_gi_corrections_readouts_take_its_calibration_energy_and_defer_depth_to_frame_geometry(
        tmp_path, qapp, backend):
    """F (T1's readouts): Stitch's GI corrections card evaluates its read-only rows from the page: the critical angle
    of a formula film at the calibration's energy, the per-frame 1/e depth when even the Manual angles cannot establish
    the physical incidence, and, with refraction, the notice that Stitch's refracted total-q I(q) has no uncertainty and no
    angular coverage; without a calibration the critical angle asks for one."""
    from xdart.gui.tabs.stitch.page import GI_MOTOR, GI_THETA
    from xdart.gui.tools import gi_correction_values as gv
    page = _page(tmp_path, backend)
    try:
        _click(page, "Grazing")
        group = page._gi_corrections
        energy = page._calibration_energy_eV()
        assert energy is not None and energy > 0
        for key, value in (("film_kind", gv.FORMULA), ("film_formula", "HfO2"), ("film_density", "9.68"),
                           ("footprint", "Unbounded"), ("absorption", True)):
            _set_row(group.rows[key], value)
        page._gi_edited(GI_MOTOR, "Manual")
        page._gi_edited(GI_THETA, "0.2")
        page._tilt_edited(("gi_tilt_motor",), "Manual")
        readouts = {key: (row.current_value(), not row.isHidden()) for key, row in group.readouts.items()}
        assert readouts["critical_angle"][1] and f"at {energy / 1000:.3f} keV (the calibration)" in readouts[
            "critical_angle"][0]
        assert readouts["depth"][1] and readouts["depth"][0].startswith("per frame"), readouts["depth"]
        assert not readouts["uncertainty"][1]
        _set_row(group.rows["refraction"], True)
        assert group.readouts["uncertainty"].current_value() == gv.REFRACTED_TOTAL_Q_NOTICE
        assert not group.readouts["uncertainty"].isHidden()
        motors = [name for name in (page._gi_catalog or ()) if name != "Manual"]
        if motors:  # a motor reads the incidence: the depth is per frame
            page._gi_edited(GI_MOTOR, motors[0])
            assert group.readouts["depth"].current_value().startswith("per frame")
        page.set_field("geometry_path", "")
        assert "choose a calibration" in group.readouts["critical_angle"].current_value()
    finally:
        assert page.shutdown().status is PageCleanup.CLEAN
        page.deleteLater()
        qapp.processEvents()


def test_t1_stitch_refuses_unreadable_saved_gi_corrections_without_changing_the_page(tmp_path, qapp):
    page = _page(tmp_path, "multigeometry")
    try:
        before = page_settings(page)
        broken = {**before, "gi_corrections": {"version": 999}}
        with pytest.raises(ValueError, match="GI corrections"):
            apply_page_settings(page, broken)
        assert page_settings(page) == before
    finally:
        _close(page, qapp)


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_b1_stitch_keeps_the_refraction_row_and_run_waits_while_it_is_on(tmp_path, qapp, backend):
    """GI-CORRECTIONS-1222 event 4, B1 (maintainer, 2026-12-01: "Hold Stitch refraction (Recommended)"). In 1.2.23 the
    GI corrections group keeps its Refraction row, so a loaded spec can turn it off. While it is on, Run waits and the
    readiness line says why (Preview refuses at preparation); turned off, that need goes."""
    from xdart.gui.tools import gi_correction_values as gv
    page = _page(tmp_path, backend)
    try:
        group = page._gi_corrections
        _click(page, "Grazing")
        for key, value in (("film_kind", gv.TYPED), ("film_delta", "15.1052745"), ("film_beta", "1.90960441"),
                           ("typed_energy", ""), ("footprint", "Unbounded"), ("fresnel", True)):
            _set_row(group.rows[key], value)
        assert "refraction" in group.rows

        def settled():  # the page's own checks finish before its readiness is read
            until = time.monotonic() + 10
            while "Checking" in page._readiness[0] and time.monotonic() < until:
                qapp.processEvents()
                time.sleep(0.01)
            return page._readiness[0]

        assert "GI corrections without refraction" not in settled() and page._run_ready
        _set_row(group.rows["refraction"], True)
        assert page._gi_value().corrections.refraction
        assert "GI corrections without refraction" in settled() and not page._run_ready

        page.run_bar.liveButton.click()
        page.run_bar.startButton.click()
        assert not page._live_watcher.watching
        assert "not yet refraction" in page.run_bar.readinessLabel.full_text()
        page.run_bar.liveButton.click()

        _set_row(group.rows["refraction"], False)
        assert "GI corrections without refraction" not in settled() and page._run_ready
    finally:
        page.shutdown()
        page.deleteLater()
        qapp.processEvents()
