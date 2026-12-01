"""Stitch and Calibrate calibration-loading, camera, and RAW acceptance rows."""

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

from tests.core.test_stitch_operation import _native_form
from tests.core.test_turned_detector import _MOTORS, _rough
from tests.xdart.pages.test_stitch_page import _Status, _dispose, _wait, qapp  # noqa: F401
from tests.xdart.scattering.test_calibration_file_link import _geometry
from tests.xdart.scattering.test_stitch_calibration_fit_dialog import _wait as _wait_calibration
from tests.xdart.scattering.test_lt_data_format import _choose
from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.stitch.page import StitchPage
from xrd_tools.analysis.stitch_operation import (
    StitchGeometryInput, StitchGeometryKind, StitchOperationRefused, capture_stitch_geometry,
)
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.io.analysis_artifact import read_analysis_artifact
from xrd_tools.io.frame_view import read_contributing_frame_view
from xrd_tools.io.image import read_image
from xrd_tools.session.instrument import InstrumentGeometry


_CAMERAS = (
    pytest.param(180, False, "x-, z+", "upright", id="upright"),
    pytest.param(180, True, "x-, z-", "upright, horizontal flip", id="upright-mirror"),
    pytest.param(270, False, "z+, x+", "90° CW", id="90-cw"),
    pytest.param(90, True, "z+, x-", "90° CW, horizontal flip", id="90-cw-mirror"),
    pytest.param(0, False, "x+, z-", "180° CW", id="180-cw"),
    pytest.param(0, True, "x+, z+", "180° CW, horizontal flip", id="180-cw-mirror"),
    pytest.param(90, False, "z-, x-", "270° CW", id="270-cw"),
    pytest.param(270, True, "z-, x+", "270° CW, horizontal flip", id="270-cw-mirror"),
)
_UPRIGHT = "x-, z+"
_RAW_SHAPE = (195, 487)
_RAW_DTYPE = ">i4"
_RAW_HEADER = b"XDART-RAW-TEST!!"
_ALIAS = {"del_angle": "DeltaMotor", "nu_angle": "NuMotor"}


def _typed_calibration(page, path):
    editor = page._rows["geometry_path"].editor
    editor.setText(str(path))
    QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)


def _record(path, rotation, flip, *, motors=None, instrument=None, mask=None):
    record = _rough("Pilatus100k", ImageOrientation(rotation=rotation, flip_horizontal=flip))
    camera = next(row.values[2] for row in _CAMERAS if row.values[:2] == (rotation, flip))
    rows, columns = camera.split(", ")
    record["xdart_setup"] = {
        "version": 1,
        "detector": {
            "model": "Pilatus100k", "raw_shape": list(_RAW_SHAPE), "raw_pixel_m": [0.000172, 0.000172],
            "binning": [1, 1], "pyfai_orientation": 3,
        },
        "camera": {"rows": rows, "columns": columns},
        "instrument": (instrument or InstrumentGeometry()).to_record(),
        "source_motors": motors or _MOTORS,
        "raw_layout": None if mask is None else {"dtype": _RAW_DTYPE, "header_bytes": len(_RAW_HEADER)},
        "mask": None if mask is None else {
            "base": "project", "path": mask.relative_to(path.parent.parent).as_posix(),
            "sha256": hashlib.sha256(mask.read_bytes()).hexdigest(),
        },
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


@pytest.mark.parametrize("rotation,flip,camera,caption", _CAMERAS)
def test_R1a_typed_selection_applies_all_eight_recorded_mountings(qapp, tmp_path, rotation, flip, camera, caption):
    path = _record(tmp_path / "calibration.json", rotation, flip)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.set_field("project_root", str(tmp_path))
        wrong = "x+, z-" if camera == _UPRIGHT else _UPRIGHT
        _choose(qapp, page._rows["camera"], wrong)
        _typed_calibration(page, path.name)
        _wait(page, qapp)
        row = page._rows["camera"].editor
        actual = (page._value("camera"), row.currentText())
        print(f"R1a mounting {rotation}/{flip}: before={wrong!r}, after={actual!r}")
        assert actual == (camera, caption)
    finally:
        _dispose(page, qapp)


def _shipped_beamline_calibration(tmp_path):
    """A copy of a released beamline pair: Pilatus 100K made at 270° CW, with its quarter-turn marker, provenance
    and xrayutilities partner, and no setup block."""
    configured = os.environ.get("XDART_TEST_DATA")
    source = Path(configured or "") / "calibration" / "pilatus100k_270cw" / "LaB6_scan7.json"
    if not configured or not source.is_file():
        pytest.skip("needs XDART_TEST_DATA with calibration/pilatus100k_270cw/LaB6_scan7.json")
    local = tmp_path / "calibration"
    local.mkdir()
    for companion in source.parent.glob(f"{source.stem}.*"):
        if companion.is_file():
            shutil.copyfile(companion, local / companion.name)
    return local / source.name


def test_R1a_picker_applies_copied_beamline_calibration(qapp, tmp_path, monkeypatch):
    path = _shipped_beamline_calibration(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.set_field("project_root", str(tmp_path))
        page.set_field("detector_rows", "512")
        page.set_field("detector_cols", "1028")
        _choose(qapp, page._rows["camera"], _UPRIGHT)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(path), ""))
        page._rows["geometry_path"].browse_button.click()
        _wait(page, qapp)
        actual = (page._value("geometry_path"), page._value("camera"),
                  int(page._value("detector_rows")), int(page._value("detector_cols")))
        print(f"R1a beamline picker: selected={actual[0]!r}, camera={actual[1]!r}, shape={actual[2:]!r}")
        assert actual == (str(path), "z-, x-", *_RAW_SHAPE)
    finally:
        _dispose(page, qapp)


def _raw_case(tmp_path):
    source = _native_form(tmp_path, "multigeometry", scans="1")
    spec = Path(source.spec_path)
    spec.write_text(spec.read_text().replace("del  nu", "DeltaMotor  NuMotor"),
                    encoding="utf-8", newline="\n")
    raw_witness = (4121, 10677, 269)
    for path in Path(source.image_dir).glob("*.raw"):
        raw = np.fromfile(path, dtype="<i4")
        raw[:len(raw_witness)] = raw_witness
        path.write_bytes(_RAW_HEADER + raw.astype(_RAW_DTYPE).tobytes())
    folder = tmp_path / "calibration"
    folder.mkdir()
    mask = folder / "asymmetric-mask.npy"
    pixels = np.zeros(_RAW_SHAPE, dtype=bool)
    pixels[17, 103] = True
    np.save(mask, pixels)
    instrument = InstrumentGeometry(motors=(("del", "DeltaMotor"), ("nu", "NuMotor")),
                                    reversed_circles=("phi",))
    calibration = _record(folder / "record.json", 90, False, motors=_ALIAS, instrument=instrument, mask=mask)
    return source, calibration, mask, raw_witness, instrument


@pytest.mark.parametrize("automatic", [True, False], ids=["auto-load", "explicit-input-preservation"])
def test_R1a_raw_preview_and_run_bind_the_same_experiment_setup(qapp, tmp_path, automatic, monkeypatch):
    source, calibration, mask, raw_witness, instrument = _raw_case(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(source)
        page.set_field("detector_rows", "512")
        page.set_field("detector_cols", "1028")
        page.set_field("raw_dtype", "<i4")
        page.set_field("raw_header_skip", "0")
        page.set_field("mask_path", "")
        _choose(qapp, page._rows["camera"], _UPRIGHT)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(calibration), ""))
        page._rows["geometry_path"].browse_button.click()
        _wait(page, qapp, catalog=True)
        # Explicit-input preservation is the parent-executable reference for the same physical scan.
        if not automatic:
            page._set_instrument(instrument)
            page.set_field("detector_rows", str(_RAW_SHAPE[0]))
            page.set_field("detector_cols", str(_RAW_SHAPE[1]))
            page.set_field("raw_dtype", _RAW_DTYPE)
            page.set_field("raw_header_skip", str(len(_RAW_HEADER)))
            page.set_field("mask_path", str(mask))
            _choose(qapp, page._rows["camera"], "z-, x-")
            _wait(page, qapp, catalog=True)

        form = page.build_form()
        form_facts = (form.detector_shape, form.raw_dtype, form.raw_header_skip, form.image_rotation,
                      form.image_flip, form.source_motors, form.mask_path == str(mask),
                      page._instrument().reversed_circles)
        print(f"R1a RAW selected: {form_facts!r}")
        page.begin_preview()
        _wait(page, qapp, catalog=True)
        preview = page._owner.prepared
        preview_status = page.run_bar.readinessLabel.full_text()
        preview_facts = None
        if preview is not None and preview.request is not None:
            plan = preview.request.plan
            receipt = plan._mask_receipt
            frame = preview.preview_members[0][0]
            layout = frame["source_snapshot"]
            decoded = read_image(
                Path(preview.form.project_root) / frame["source_path"], detector_shape=tuple(layout["raw_shape"]),
                raw_dtype=layout["raw_dtype"], raw_header_skip=layout["raw_header_bytes"], exact_frame=True,
            )
            preview_facts = (plan.geometry.request.image_rotation, plan.geometry.request.source_motors,
                             None if receipt is None else receipt.sha256,
                             None if receipt is None else np.flatnonzero(np.frombuffer(receipt.pixels, dtype=bool)).tolist(),
                             layout["raw_dtype"], layout["raw_header_bytes"],
                             decoded.shape, tuple(map(int, decoded.flat[:len(raw_witness)])))
        print(f"R1a RAW Preview: {preview_status!r}; admitted={preview_facts!r}")

        start_enabled = page.run_bar.startButton.isEnabled()
        page.begin_run()
        _wait(page, qapp, catalog=True)
        output = tuple(sorted((tmp_path / "output").glob("*.nexus")))
        run_status = page.run_bar.readinessLabel.full_text()
        run_raw = None
        same_binding = False
        if len(output) == 1:
            payload = read_analysis_artifact(output[0])
            scan = payload.contributing_frames[0]["key"].split("/")[0][5:]
            frame = read_contributing_frame_view(output[0], 0, scan=scan, artifact_payload=payload, full_raw=True)
            if frame.raw is not None:
                # The result's Full Raw is in the calibrated frame. A 90° turn maps
                # the stored top-left row witness to the bottom of the first column.
                run_raw = (frame.raw.shape, tuple(map(int, frame.raw[-len(raw_witness):, 0][::-1])))
            same_binding = preview is not None and payload.provenance_json == preview.request.provenance_json
        print(f"R1a RAW Run: enabled={start_enabled!r}, {run_status!r}; "
              f"outputs={[path.name for path in output]!r}, raw={run_raw!r}, same_binding={same_binding!r}")

        mapping = tuple(sorted(_ALIAS.items()))
        assert (
            form_facts, preview_facts, start_enabled, len(output), run_raw, same_binding,
        ) == (
            (_RAW_SHAPE, _RAW_DTYPE, len(_RAW_HEADER), 90, False, mapping, True, ("phi",)),
            (90, mapping, hashlib.sha256(mask.read_bytes()).hexdigest(), [17 * 487 + 103],
             _RAW_DTYPE, len(_RAW_HEADER), _RAW_SHAPE, raw_witness),
            True, 1, (_RAW_SHAPE[::-1], raw_witness), True,
        )
    finally:
        _dispose(page, qapp)


def _capture(path, rotation, flip):
    try:
        receipt = capture_stitch_geometry(StitchGeometryInput(
            path, StitchGeometryKind.PYFAI_GONIOMETER_JSON, source_motors=tuple(sorted(_MOTORS.items())),
            image_rotation=rotation, image_flip=flip))
    except StitchOperationRefused as error:
        return error.code, str(error)
    return "admitted", (receipt.request.image_rotation, receipt.request.image_flip)


@pytest.mark.parametrize("rotation,flip,_camera,caption", [row for row in _CAMERAS if row.id != "270-cw"])
def test_R3a_beamline_refusal_uses_the_selected_camera_caption(tmp_path, rotation, flip, _camera, caption):
    path = _record(tmp_path / "calibration.json", 90, False)
    admitted = _capture(path, 90, False)
    refused = _capture(path, rotation, flip)
    print(f"R3a beamline caption {caption!r}: matching={admitted!r}, different={refused!r}")
    assert admitted == ("admitted", (90, False))
    assert refused[0] == "GEOMETRY_CAMERA_MISMATCH"
    assert "Calibration camera: 270° CW." in refused[1]
    assert f"Selected camera: {caption}." in refused[1]
    assert "Advanced ▸ Camera orientation, select 270° CW, or calibrate" in refused[1]


def test_R3a_shipped_beamline_file_names_both_cameras(tmp_path):
    path = _shipped_beamline_calibration(tmp_path)
    admitted = _capture(path, 90, False)
    refused = _capture(path, 180, False)
    print(f"R3a shipped beamline file: matching={admitted!r}, upright={refused!r}")
    assert admitted == ("admitted", (90, False))
    assert refused[0] == "GEOMETRY_CAMERA_MISMATCH"
    assert "Calibration camera: 270° CW." in refused[1]
    assert "Selected camera: upright." in refused[1]
    assert "Advanced ▸ Camera orientation, select 270° CW, or calibrate" in refused[1]


@pytest.mark.parametrize("rotation,flip,camera,caption", _CAMERAS)
def test_R3a_mismatch_retains_camera_draft_and_names_physical_mountings(qapp, tmp_path, rotation, flip, camera, caption):
    form = _native_form(tmp_path, "multigeometry", scans="1")
    path = _record(tmp_path / "calibration.json", rotation, flip)
    row_values = _CAMERAS[4] if camera == _UPRIGHT else _CAMERAS[0]
    other_rotation, other_flip, other_camera, other_caption = row_values.values
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        _typed_calibration(page, path)
        _wait(page, qapp)
        # Exercise the real control even when 1.2.21 has already left this value selected.
        _choose(qapp, page._rows["camera"], camera)
        _choose(qapp, page._rows["camera"], other_camera)
        draft = page.build_form()
        page.begin_preview()
        _wait(page, qapp)
        preview = (page._value("camera"), page._owner.prepared is not None,
                   page.run_bar.readinessLabel.full_text())
        allowed = _capture(path, rotation, flip)
        refused = _capture(path, other_rotation, other_flip)
        print(f"R3a camera {rotation}/{flip}: draft={(draft.image_rotation, draft.image_flip)!r}; "
              f"Preview={preview!r}; matching={allowed!r}; different={refused!r}")

        assert (draft.image_rotation, draft.image_flip, preview[0]) == (other_rotation, other_flip, other_camera)
        assert allowed == ("admitted", (rotation, flip))
        assert (preview[1], refused[0]) == (False, "GEOMETRY_CAMERA_MISMATCH")
        message = refused[1]
        assert f"Calibration camera: {caption}." in message
        assert f"Selected camera: {other_caption}." in message
        assert f"Advanced ▸ Camera orientation, select {caption}, or calibrate" in message
        # The page's own Preview refusal is what the user reads.
        assert f"Calibration camera: {caption}." in preview[2]
        assert f"Selected camera: {other_caption}." in preview[2]
        assert f"Advanced ▸ Camera orientation, select {caption}, or calibrate" in preview[2]
    finally:
        _dispose(page, qapp)


def test_R6_linked_dialog_and_page_agree_and_preserve_sources_and_drafts(qapp, tmp_path):
    form = _native_form(tmp_path, "multigeometry", scans="1")
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    _geometry(first, 90, 1.0147)
    _geometry(second, 270, .9)
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.set_field("project_root", str(tmp_path))
        _typed_calibration(page, first)
        _wait(page, qapp)
        page.calibrate_button.click()
        _wait(page, qapp)
        dialog = page._calibration_dialog
        first_facts = (page._value("camera"), ", ".join(dialog.camera.value().to_xu()),
                       dialog._text("beam_detector"), dialog._text("rough_distance"))
        print(f"R6 first link: {first_facts!r}; seed={dialog._text('refine_seed_path')!r}")

        for key, value in (("source", form.spec_path), ("images", form.image_dir), ("stem", "sample_scan1_"),
                           ("scan", "1"), ("shape", "195, 487"), ("dtype", "int32"), ("header", "0")):
            dialog._set_field_text(key, value)
        dialog._set_field_text("rms", ".023")
        _wait_calibration(dialog)
        dialog.list_button.click()
        _wait_calibration(dialog)
        dialog.prepare_button.click()
        _wait_calibration(dialog)
        staged = tuple(frame.identity for frame in dialog.frames)
        print(f"R6 staging: metadata={dialog.selection.rowCount()!r}; frames={len(staged)!r}; "
              f"status={dialog.status.text()!r}")
        _typed_calibration(page, second)
        _wait(page, qapp)
        second_facts = (page._value("camera"), ", ".join(dialog.camera.value().to_xu()),
                        dialog._text("beam_detector"), dialog._text("rough_distance"),
                        Path(dialog._text("source")).name, dialog._text("rms"), page._calibration_dialog is dialog,
                        len(staged), staged == tuple(frame.identity for frame in dialog.frames))
        print(f"R6 second link: {second_facts!r}; seed={dialog._text('refine_seed_path')!r}")

        dialog._set_field_text("rough_distance", "901")
        dialog.hide()
        page.calibrate_button.click()
        _wait(page, qapp)
        same_file_facts = (dialog._text("rough_distance"), Path(dialog._text("source")).name, dialog._text("rms"),
                           Path(dialog._text("refine_seed_path")).name)
        dialog._set_field_text("refine_seed_path", str(first))
        qapp.processEvents()
        seed_facts = (Path(dialog._text("refine_seed_path")).name, dialog._text("rough_distance"),
                      ", ".join(dialog.camera.value().to_xu()), Path(page._value("geometry_path")).name)
        print(f"R6 repeat and standalone seed: same={same_file_facts!r}; independent={seed_facts!r}")

        assert (first_facts, second_facts, same_file_facts, seed_facts) == (
            ("z-, x-", "z-, x-", "Pilatus100k", "1014.7"),
            ("z+, x+", "z+, x+", "Pilatus100k", "900", "sample", ".023", True, 2, True),
            ("901", "sample", ".023", "second.json"),
            ("first.json", "901", "z+, x+", "second.json"),
        )
    finally:
        _dispose(page, qapp)
