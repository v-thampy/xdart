"""Calibrate's accepted save, compatible re-fit, and descriptive-copy oracles."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from tests.core.test_calibration_setup_rows_core import _copied_preframe_data
from tests.core.test_stitch_operation import _native_form
from tests.xdart.pages.live_per_scan_support import wait_until
from tests.xdart.pages.test_calibration_setup_rows_gui import _record, _shipped_beamline_calibration
from tests.xdart.pages.test_stitch_page import _wait as _wait_page
from tests.xdart.scattering.test_calibration_quick_chain import _configure, _quick_card, _rsm_pair, _run, _type, qapp
from tests.xdart.scattering.test_lt_data_format import _choose
from tests.xdart.scattering.test_stitch_calibration_fit_dialog import (
    _dispose, _page_with_dialog, _save_to, _wait,
)
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.core.geometry.camera import stitch_camera
from xrd_tools.integrate.calibration_seed import calibration_seed_inputs
from xrd_tools.integrate.calibration_setup import read_calibration_setup
from xrd_tools.integrate.stitch_calibration import paired_xu_calibration


def _settle_page(page, qapp):
    wait_until(qapp, lambda: not page._setup_observer.computing)
    _wait_page(page, qapp)


def _choose_dialog_action(qapp, action, *labels):
    """Select actual buttons in the modals opened by a mounted shared action."""
    picked = []
    timer = QtCore.QTimer()
    timer.setInterval(10)

    def answer():
        modal = qapp.activeModalWidget()
        if not isinstance(modal, QtWidgets.QMessageBox):
            return
        label = labels[len(picked)] if len(picked) < len(labels) else None
        matches = [button for button in modal.buttons() if label is not None and button.text() == label]
        if len(matches) != 1:
            picked.append(modal.windowTitle())
            modal.reject()
        else:
            picked.append(label)
            matches[0].click()

    timer.timeout.connect(answer)
    timer.start()
    try:
        action()
    finally:
        timer.stop()
    assert picked == list(labels)


def _write_mask(path, shape, pixel):
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[pixel] = 1
    np.save(path, mask)
    return sha256(path.read_bytes()).hexdigest()


def _rough_controls(dialog, mask):
    dialog.camera.set_value(stitch_camera(ImageOrientation(rotation=90)))
    dialog.rough_mode.setCurrentIndex(dialog.rough_mode.findData("manual"))
    for key, value in (("beam_detector", "Pilatus100k"), ("rough_distance", "1014.7173"),
                       ("beam_pixel", "97.25, 243.5"), ("rough_energy", "13.000007"), ("mask", str(mask))):
        dialog._set_field_text(key, value)


def _bundle(primary):
    partner = primary.with_name(primary.stem + ".xu.json")
    return primary, primary.with_suffix(".json.provenance.json"), partner, partner.with_suffix(".json.provenance.json")


def test_r1b_read_actual_emitted_records_and_adopt_saved_bytes(qapp, tmp_path, monkeypatch):
    mask = tmp_path / "mask.npy"
    mask_digest = _write_mask(mask, (195, 487), (23, 41))
    other = tmp_path / "old-mask.npy"
    _write_mask(other, (195, 487), (17, 103))
    page, dialog = _page_with_dialog(tmp_path)
    try:
        _rough_controls(dialog, mask)
        target = tmp_path / "calibration" / "rough.json"
        _save_to(monkeypatch, target)
        events = []
        dialog.calibrationSaved.disconnect(page._adopt_calibration)
        dialog.calibrationSaved.connect(lambda path, backend: events.append((path, backend)))
        dialog.save_rough_button.click()
        assert dialog.active()
        dialog.camera.set_value(stitch_camera(ImageOrientation(rotation=180)))
        dialog._set_field_text("rough_distance", "999")
        dialog._set_field_text("mask", str(other))
        _wait(dialog)
        _settle_page(page, qapp)
        assert page._value("geometry_path") == ""
        assert events == [(str(target), "multigeometry")]
        page._adopt_calibration(*events[0])
        _settle_page(page, qapp)

        saved_bytes = target.read_bytes()
        setup = read_calibration_setup(target, tmp_path)
        partner = paired_xu_calibration(target)
        pair_pin = json.loads(partner.with_suffix(".json.provenance.json").read_bytes())
        assert events == [(str(target), "multigeometry")]
        assert (page._value("geometry_path"), page._value("camera"), page._value("mask_path")) == (
            str(target), "z-, x-", str(mask),
        )
        assert setup.mask.path == mask and setup.mask.sha256 == mask_digest and not setup.mask.problem
        assert setup.camera.to_xu() == ("z-", "x-")
        assert setup.raw_layout is None and setup.detector.raw_shape == (195, 487)
        assert setup.detector.raw_pixel_m == (0.000172, 0.000172)
        assert setup.record["param"][0] == pytest.approx(1.0147173)
        assert pair_pin["pyfai_calibration"]["sha256"] == sha256(saved_bytes).hexdigest()
        assert setup.identity == read_calibration_setup(target, tmp_path).identity
        assert target.read_bytes() == saved_bytes
        seed = calibration_seed_inputs(target, setup=setup, fallback_instrument=dialog.geometry_editor.value())
        assert seed["instrument"] == setup.instrument
        assert seed["beam_px"] == pytest.approx((97.25, 243.5))
        assert seed["distance_m"] == pytest.approx(1.0147173)
        print(f"R1b committed {setup.camera.to_xu()} {setup.detector.raw_shape}, distance {setup.record['param'][0]}, "
              f"mask {setup.mask.sha256}, one adoption and paired pin {pair_pin['pyfai_calibration']['sha256']}")
    finally:
        _dispose(page)


def test_R3a_fit_bound_save_as_requires_a_fresh_fit(qapp, tmp_path, monkeypatch):
    pair = _rsm_pair(tmp_path / "calibrant")
    initial = _record(tmp_path / "initial.json", 270, False)
    unchanged = initial.read_bytes()
    page, dialog = _page_with_dialog(tmp_path, seed_path=initial)
    try:
        _settle_page(page, qapp)
        _choose(qapp, page._rows["camera"], "z-, x-")
        _wait(dialog)
        target = tmp_path / "calibration" / "fresh.json"
        _save_to(monkeypatch, target)
        assert dialog.save_as_button.toolTip()
        dialog.save_as_button.click()
        assert "fit the changed setup" in dialog.status.text().lower()
        assert page._value("geometry_path") == str(initial)
        assert all(not path.exists() for path in _bundle(target))
        assert dialog.camera.value().to_xu() == ("z-", "x-")

        card = _quick_card(dialog)
        _configure(dialog, card, pair)
        status = _run(dialog, card)
        assert dialog.fit is not None, status
        fit = dialog.fit.asset["calibration"]
        assert fit["param"][0] == pytest.approx(0.500, abs=0.001)
        rms = dialog.fit.rms_q
        assert rms < 0.005
        dialog.save_button.click()
        _wait(dialog)
        _settle_page(page, qapp)
        assert page._value("geometry_path") == str(target)
        setup = read_calibration_setup(target, tmp_path)
        assert setup.camera.to_xu() == ("z-", "x-")
        assert setup.native_orientation.rotation == 90
        assert paired_xu_calibration(target).is_file()
        assert initial.read_bytes() == unchanged
        print(f"R3a retained camera edit without publication, then saved refit {fit['param'][0]} m "
              f"at {setup.camera.to_xu()} with RMS q {rms}")
    finally:
        _dispose(page)


def test_r3b_descriptive_save_as_preserves_fit_and_publication_custody(qapp, tmp_path, monkeypatch):
    primary = _shipped_beamline_calibration(tmp_path)
    originals = {path: path.read_bytes() for path in _bundle(primary)}
    assert sha256(originals[primary]).hexdigest() == "129782b036cd44259133a5a8919f13f019fc1a5abd00b4dd756e90ea2555fcb6"
    assert sha256(originals[_bundle(primary)[2]]).hexdigest() == (
        "d23dba8305fa5a281388d5148c4ae2eb2f365f4a1908443c3d597430069c5940"
    )
    original_setup = read_calibration_setup(primary, tmp_path)
    form = _native_form(tmp_path, "multigeometry", scans="1")
    spec = Path(form.spec_path)
    spec.write_text(spec.read_text().replace("del", "ttH").replace("-10", "0"), encoding="utf-8")
    page, dialog = _page_with_dialog(tmp_path, seed_path=primary)
    try:
        _settle_page(page, qapp)
        # Both a touching editor draft and an unrelated source draft are present.
        _type(page._rows["source_motors"].editor, "del_angle=ttH, nu_angle=nu")
        draft = tmp_path / "different-calibrant.spec"
        dialog._set_field_text("source", str(draft))
        dialog.camera.set_value(stitch_camera(ImageOrientation(rotation=180)))
        _wait(dialog)
        assert dialog.save_as_button.toolTip()
        assert dialog._text("source") == str(draft)
        discard = ("Discard setup changes",)
        _save_to(monkeypatch, "")
        _choose_dialog_action(qapp, dialog.save_as_button.click, *discard)
        assert page._value("geometry_path") == str(primary)
        assert dialog._text("source") == str(draft)
        assert page._value("source_motors") == "del_angle=ttH, nu_angle=nu"

        occupied = primary.with_name("occupied.json")
        orphan = _bundle(occupied)[2]
        orphan.write_bytes(b"orphan companion")
        _save_to(monkeypatch, occupied)
        _choose_dialog_action(qapp, dialog.save_as_button.click, *discard)
        assert not occupied.exists() and orphan.read_bytes() == b"orphan companion"
        assert page._value("geometry_path") == str(primary)
        assert dialog._text("source") == str(draft)
        assert page._value("source_motors") == "del_angle=ttH, nu_angle=nu"

        copied = primary.with_name("derived.json")
        _save_to(monkeypatch, copied)
        _choose_dialog_action(qapp, dialog.save_as_button.click, *discard)
        _wait(dialog)
        _settle_page(page, qapp)
        assert page._value("geometry_path") == str(copied), dialog.status.text()
        assert dialog._text("source") == str(draft)
        # The exact fit retains more digits than the Instrument editor displays.
        assert not dialog._has_unsaved_setup()
        assert {path: path.read_bytes() for path in _bundle(primary)} == originals
        original_record, copied_record = (json.loads(path.read_bytes()) for path in (primary, copied))
        copied_record.pop("xdart_setup")
        assert copied_record == original_record
        provenance = json.loads(copied.with_suffix(".json.provenance.json").read_bytes())
        for field in ("frames", "automatic_refinement", "calibration_conditioning"):
            assert provenance[field] == original_setup.provenance[field]
        setup = read_calibration_setup(copied, tmp_path)
        assert dict(setup.source_motors) == {"del_angle": "ttH", "nu_angle": "nu"}
        assert replace(setup.instrument, motors=original_setup.instrument.motors) == original_setup.instrument
        partner = paired_xu_calibration(copied)
        xu = json.loads(partner.read_bytes())
        assert xu["acquisition"]["source_motors"] == {"del": "ttH", "nu": "nu"}
        assert xu["acquisition"]["detector_offsets_deg"] == original_setup.partner_record["acquisition"]["detector_offsets_deg"]
        assert xu["validation"]["validated_scan_domain_source_deg"] == {"del": [6.0, 56.0], "nu": [0.0, 0.0]}

        # Attach the actual processing source after the independent dialog actions.
        page.load_form(form)
        page.set_field("geometry_path", str(copied))
        for mode in ("pyFAI MultiGeometry", "xrayutilities histogram"):
            page.set_field("backend", mode)
            _settle_page(page, qapp)
            page.begin_preview()
            _settle_page(page, qapp)
            assert page._owner.prepared is not None and page._owner.prepared.requests, dialog.status.text()
            print(f"R3b {mode} prepared alias {page._value('source_motors')}")
        print(f"R3b source unchanged; native and XU pins validated at {copied.name}, {partner.name}")
    finally:
        _dispose(page)


def test_r3b_descriptive_save_as_legacy_and_refusal(qapp, tmp_path, monkeypatch):
    _copied_preframe_data(tmp_path)
    source = tmp_path / "LaB6_11p27keV_dist_p33m_scan7.json"
    assert sha256(source.read_bytes()).hexdigest() == "28d7774da918c50b45fdd129ca1017372d36dbc94d508015a8d739bc8fc24b60"
    original = {path: path.read_bytes() for path in _bundle(source)}
    mask_a = tmp_path / "masks" / "a.npy"
    mask_a_sha = _write_mask(mask_a, (512, 1028), (7, 19))
    mask_b = tmp_path / "masks" / "b.npy"
    mask_b_sha = _write_mask(mask_b, (512, 1028), (17, 103))
    page, dialog = _page_with_dialog(tmp_path, seed_path=source)
    try:
        _settle_page(page, qapp)
        _choose(qapp, page._rows["camera"], "x+, z-")
        page.set_field("mask_path", str(mask_a))
        _wait(dialog)
        copied = tmp_path / "legacy-derived.json"
        _save_to(monkeypatch, copied)
        dialog.save_as_button.click()
        _wait(dialog)
        _settle_page(page, qapp)
        assert page._value("geometry_path") == str(copied), dialog.status.text()
        setup = read_calibration_setup(copied, tmp_path)
        assert setup.preframe and setup.native_orientation.rotation == 0
        assert setup.mask.sha256 == mask_a_sha and setup.mask.locator == "masks/a.npy"
        copied_record = setup.record
        authored = copied_record.pop("xdart_setup")
        assert "camera" not in authored and "raw_layout" not in authored
        prior = read_calibration_setup(source, tmp_path)
        assert copied_record == prior.record
        assert setup.warning == prior.warning and "pre-frame" in setup.warning.lower()
        raw = np.zeros((512, 1028), dtype=np.int32)
        raw[0, 0] = 77
        projected = setup.native_orientation.apply(raw)
        assert projected[0, 0] == 77
        np.testing.assert_array_equal(projected, prior.native_orientation.apply(raw))
        assert setup.raw_layout is None and setup.primary_sha256 != prior.primary_sha256
        assert {path: path.read_bytes() for path in _bundle(source)} == original
        assert paired_xu_calibration(copied).read_bytes() == original[_bundle(source)[2]]

        partner = _bundle(source)[2]
        partner.write_bytes(original[partner] + b"\n")
        page.set_field("geometry_path", str(source))
        _settle_page(page, qapp)
        native_only = tmp_path / "native-only.json"
        _save_to(monkeypatch, native_only)
        _choose_dialog_action(qapp, dialog.save_as_button.click, "Cancel")
        assert all(not path.exists() for path in _bundle(native_only))
        _choose_dialog_action(qapp, dialog.save_as_button.click, "Save native only")
        _wait(dialog)
        _settle_page(page, qapp)
        assert native_only.is_file() and not _bundle(native_only)[2].exists()

        np.save(mask_a, np.zeros((512, 1028), dtype=np.uint8))
        invalid = read_calibration_setup(copied, tmp_path)
        assert invalid.mask.problem and invalid.mask.sha256 == mask_a_sha
        form = _native_form(tmp_path, "multigeometry", scans="1")
        for raw in Path(form.image_dir).glob("*.raw"):
            (10 + np.indices((512, 1028))[0] % 53).astype("<i4").tofile(raw)
        page.load_form(replace(form, detector_shape=(512, 1028)))
        page.set_field("geometry_path", str(copied))
        _settle_page(page, qapp)
        if page._value("camera") == "x+, z-":
            _choose(qapp, page._rows["camera"], "x-, z+")
        _choose(qapp, page._rows["camera"], "x+, z-")
        page.begin_preview()
        _settle_page(page, qapp)
        assert page._owner.prepared is None
        assert "mask" in page.run_bar.readinessLabel.full_text().lower()
        page.set_field("mask_path", str(mask_b))
        page.begin_preview()
        _settle_page(page, qapp)
        assert page._owner.prepared is not None, page.run_bar.readinessLabel.full_text()
        mask_receipt = page._owner.prepared.requests[0].plan._mask_receipt
        assert Path(mask_receipt.resolved_path) == mask_b and mask_receipt.sha256 == mask_b_sha
        pixels = np.frombuffer(mask_receipt.pixels, dtype=bool).reshape(mask_receipt.shape)
        assert pixels.sum() == 1 and pixels[17, 103]
        print(f"R3b preserved turn {setup.native_orientation.rotation} and frozen XU geometry, "
              f"refused a stale pair unless explicitly native-only, verified replacement mask SHA {mask_receipt.sha256}")
    finally:
        _dispose(page)


def test_legacy_preview_keeps_fitted_arm_after_dialog_relinks(qapp, tmp_path):
    _copied_preframe_data(tmp_path)
    primary = tmp_path / "LaB6_11p27keV_dist_p33m_scan7.json"
    form = _native_form(tmp_path, "multigeometry", scans="1")
    for raw in Path(form.image_dir).glob("*.raw"):
        np.full((512, 1028), 21, dtype="<i4").tofile(raw)
    page, dialog = _page_with_dialog(tmp_path)
    try:
        page.load_form(replace(form, detector_shape=(512, 1028)))
        page.set_field("geometry_path", str(primary))
        _settle_page(page, qapp)
        _wait(dialog)
        assert dialog._text("refine_seed_path") == str(primary)
        fitted_zeros = {"nu": 1.1568065227301052, "del": -1.9621865586284692}
        assert dialog.geometry_editor.value().arm_zeros() == pytest.approx(fitted_zeros)
        if page._value("camera") == "x+, z-":
            _choose(qapp, page._rows["camera"], "x-, z+")
        _choose(qapp, page._rows["camera"], "x+, z-")
        page.begin_preview()
        _settle_page(page, qapp)
        assert page._owner.prepared is not None, page.run_bar.readinessLabel.full_text()
        setup = read_calibration_setup(primary, tmp_path)
        assert setup.instrument.arm_zeros() == pytest.approx(fitted_zeros)
        assert setup.provenance["instrument_geometry"]["zeros"] == {"nu": 0.0, "del": 0.0}
    finally:
        _dispose(page)


@pytest.mark.parametrize("control", ("mask", "raw-layout"))
def test_save_as_asks_before_discarding_overlapping_default_edits(qapp, tmp_path, monkeypatch, control):
    a, b, c = (tmp_path / "masks" / f"{name}.npy" for name in ("a", "b", "c"))
    for path, pixel in zip((a, b, c), ((7, 19), (17, 103), (23, 41))):
        _write_mask(path, (195, 487), pixel)
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    primary = _record(calibration / "original.json", 90, False, mask=a)
    original = primary.read_bytes()
    page, dialog = _page_with_dialog(tmp_path)
    try:
        dialog.raw_layout.setCurrentIndex(dialog.raw_layout.findData("manual"))
        dialog._set_field_text("mask", str(a))
        dialog._set_field_text("dtype", ">i4")
        dialog._set_field_text("header", "16")
        page.set_field("geometry_path", str(primary))
        _settle_page(page, qapp)
        _wait(dialog)
        assert dialog._text("refine_seed_path") == str(primary)
        assert page._value("mask_path") == str(a)
        assert (page._value("raw_dtype"), page._value("raw_header_skip")) == (">i4", "16")

        if control == "mask":
            page.set_field("mask_path", str(b))
            dialog._set_field_text("mask", str(c))
        else:
            page.set_field("raw_dtype", "<u4")
            page.set_field("raw_header_skip", "24")
            dialog._set_field_text("dtype", ">u4")
            dialog._set_field_text("header", "32")
        _wait(dialog)

        destination = calibration / "copied.json"
        picker_calls = []

        def picker(*_args, **_kwargs):
            picker_calls.append("save")
            return str(destination), ""

        def cancel_picker(*_args, **_kwargs):
            picker_calls.append("equal")
            return "", ""

        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", picker)
        _choose_dialog_action(qapp, dialog.save_as_button.click, "Cancel")
        assert not picker_calls and all(not path.exists() for path in _bundle(destination))
        assert page._value("geometry_path") == str(primary) and primary.read_bytes() == original
        assert page._value("mask_path") == str(b if control == "mask" else a)
        assert page._value("raw_header_skip") == ("24" if control == "raw-layout" else "16")
        assert dialog._text("mask") == str(c if control == "mask" else a)
        assert dialog._text("header") == ("32" if control == "raw-layout" else "16")

        if control == "mask":
            dialog._set_field_text("mask", "masks/b.npy")
        else:
            dialog._set_field_text("dtype", "uint32")
            dialog._set_field_text("header", "24")
        _wait(dialog)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", cancel_picker)
        _choose_dialog_action(qapp, dialog.save_as_button.click)
        assert picker_calls == ["equal"]
        assert not destination.exists() and page._value("geometry_path") == str(primary)

        if control == "mask":
            dialog._set_field_text("mask", str(c))
        else:
            dialog._set_field_text("dtype", ">u4")
            dialog._set_field_text("header", "32")
        _wait(dialog)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", picker)
        _choose_dialog_action(qapp, dialog.save_as_button.click, "Discard setup changes")
        _wait(dialog)
        _settle_page(page, qapp)
        assert picker_calls == ["equal", "save"]
        assert page._value("geometry_path") == str(destination), dialog.status.text()
        saved = read_calibration_setup(destination, tmp_path)
        assert saved.mask.path == (b if control == "mask" else a)
        assert (saved.raw_layout.dtype, saved.raw_layout.header_bytes) == (
            ("<u4", 24) if control == "raw-layout" else (">i4", 16)
        )
        assert primary.read_bytes() == original
        print(f"Save As {control}: conflict cancelled before the picker, equal values needed no prompt, "
              "and discard published the page's values")
    finally:
        _dispose(page)
