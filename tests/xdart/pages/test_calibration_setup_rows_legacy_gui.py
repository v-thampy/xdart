"""Stitch legacy calibration selection and rough-save lifecycle acceptance rows."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from tests.core.test_turned_detector import _rough
from tests.xdart.pages.live_per_scan_support import wait_until
from tests.xdart.scattering.test_stitch_calibration_fit_dialog import _dispose, _page_with_dialog, _save_to, _wait
from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.stitch.page import StitchPage
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.core.geometry.camera import stitch_camera
from xrd_tools.integrate.stitch_calibration import CalibrationFit, paired_xu_calibration, save_calibration_pair
from xrd_tools.session.instrument import InstrumentGeometry


class _Status:
    def show(self, *_args):
        pass


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _json(path):
    return json.loads(path.read_bytes())


def _provenance(path):
    return path.with_suffix(path.suffix + ".provenance.json")


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _notice(page):
    return f'{page._rows["camera"].toolTip()} {page.run_bar.readinessLabel.toolTip()}'.lower()


def _added(before, after, words):
    """Whether the notice gained one of these words after the selection. The Camera row's own tooltip already says
    "camera" and "frame", so only a new mention counts."""
    return any(after.count(word) > before.count(word) for word in words)


def _observed_after_selection(qapp, expected):
    # A released page can never reach the new condition, but its current state still
    # needs to be observed and the remaining steps need to execute.
    try:
        wait_until(qapp, expected, timeout_ms=2500)
    except AssertionError:
        pass


def test_r1b_rough_save_after_project_change_is_adopted_only_on_explicit_selection(qapp, tmp_path, monkeypatch):
    before = tmp_path / "original"
    after = tmp_path / "new"
    before.mkdir()
    after.mkdir()
    mask = before / "mask.npy"
    pixels = np.zeros((195, 487), dtype=np.uint8)
    pixels[23, 41] = 1
    np.save(mask, pixels)
    page, dialog = _page_with_dialog(before)
    try:
        orientation = ImageOrientation(rotation=90)
        dialog.camera.set_value(stitch_camera(orientation))
        dialog.rough_mode.setCurrentIndex(dialog.rough_mode.findData("manual"))
        for key, value in (("beam_detector", "Pilatus100k"), ("rough_distance", "1014.7173"),
                           ("beam_pixel", "97.25, 243.5"), ("rough_energy", "13.000007"),
                           ("mask", str(mask))):
            dialog._set_field_text(key, value)
        target = before / "calibration" / "rough.json"
        _save_to(monkeypatch, target)
        saved = []
        dialog.calibrationSaved.connect(lambda path, backend: saved.append((path, backend)))
        dialog.save_rough_button.click()
        assert dialog.active(), dialog.status.text()
        page.set_field("project_root", str(after))
        _wait(dialog)
        saved_while_elsewhere = page._value("geometry_path")
        read_under_other_project = page.run_bar.readinessLabel.toolTip()
        print("rough Save, project changed", target.is_file(), "emitted", bool(saved),
              "page calibration", repr(saved_while_elsewhere), "notice", repr(read_under_other_project))
        record = _json(target)
        setup = record.get("xdart_setup")
        partner = paired_xu_calibration(target)
        pair_pins = _json(_provenance(partner))
        print("rough Save", "strict pair", partner.is_file(), "raw default", (setup or {}).get("raw_layout"),
              "mask", (setup or {}).get("mask"), "fit kind", _json(_provenance(target))["calibration_kind"])

        page.set_field("project_root", str(before))
        page.set_field("geometry_path", str(target))
        _observed_after_selection(qapp, lambda: page._value("camera") == "z-, x-"
                                  and page._value("mask_path") == str(mask))
        adopted = (page._value("camera"), page._value("mask_path"),
                   page._value("detector_rows"), page._value("detector_cols"))
        print("explicit selection in original Project", adopted)
        assert saved == [(str(target), "multigeometry")]
        assert saved_while_elsewhere != str(target)
        assert pair_pins["pyfai_calibration"]["sha256"] == sha256(target.read_bytes()).hexdigest()
        assert pair_pins["xu_calibration"]["sha256"] == sha256(partner.read_bytes()).hexdigest()
        assert adopted[:2] == ("z-, x-", str(mask))
        assert tuple(map(int, adopted[-2:])) == (195, 487)
        assert setup["raw_layout"] is None
        assert setup["camera"] == {"rows": "z-", "columns": "x-"}
        assert setup["mask"] == {
            "base": "project", "path": "mask.npy", "sha256": sha256(mask.read_bytes()).hexdigest(),
        }
    finally:
        _dispose(page)


def test_r1b_rough_save_adopts_the_saved_file_not_a_later_dialog_draft(qapp, tmp_path, monkeypatch):
    saved_mask, draft_mask = tmp_path / "mask.npy", tmp_path / "old-mask.npy"
    for path, pixel in ((saved_mask, (23, 41)), (draft_mask, (17, 103))):
        pixels = np.zeros((195, 487), dtype=np.uint8)
        pixels[pixel] = 1
        np.save(path, pixels)
    page, dialog = _page_with_dialog(tmp_path)
    try:
        dialog.camera.set_value(stitch_camera(ImageOrientation(rotation=90)))
        dialog.rough_mode.setCurrentIndex(dialog.rough_mode.findData("manual"))
        for key, value in (("beam_detector", "Pilatus100k"), ("rough_distance", "1014.7173"),
                           ("beam_pixel", "97.25, 243.5"), ("rough_energy", "13.000007"),
                           ("mask", str(saved_mask))):
            dialog._set_field_text(key, value)
        target = tmp_path / "calibration" / "rough.json"
        _save_to(monkeypatch, target)
        saved = []
        dialog.calibrationSaved.connect(lambda path, backend: saved.append((path, backend)))
        dialog.save_rough_button.click()
        assert dialog.active(), dialog.status.text()
        # While a save runs Calibrate locks only its job buttons, so its fields stay editable.
        dialog.camera.set_value(stitch_camera(ImageOrientation(rotation=180)))
        dialog._set_field_text("rough_distance", "999")
        dialog._set_field_text("mask", str(draft_mask))
        _wait(dialog)
        _observed_after_selection(qapp, lambda: page._value("mask_path") == str(saved_mask))
        adopted = (Path(page._value("geometry_path")), page._value("camera"), page._value("mask_path"))
        print("rough Save with a later dialog draft", "emitted", saved, "adopted", adopted,
              "saved setup mask", (_json(target).get("xdart_setup") or {}).get("mask"))
        assert saved == [(str(target), "multigeometry")]
        assert adopted == (target, "z-, x-", str(saved_mask))
    finally:
        # The later draft is deliberately unsaved; retire through the host instead of prompting.
        _dispose(page)


@pytest.mark.parametrize("origin", ["primary-provenance", "contemporary-partner", "quarter-marker", "no-evidence"])
def test_r4a_legacy_picker_uses_qualified_camera_evidence(qapp, tmp_path, origin):
    page = StitchPage(empty_host_services(_Status()))
    try:
        path = tmp_path / "legacy.json"
        instrument = InstrumentGeometry().to_record()
        native = ImageOrientation(rotation=0, flip_horizontal=True)
        quarter = ImageOrientation(rotation=90)
        native_record = _rough("Pilatus100k", native)
        if origin == "contemporary-partner":
            fit = CalibrationFit("multigeometry", {
                "calibration": native_record,
                "provenance": {
                    "frames": [], "source_motors": {"del_angle": "del", "nu_angle": "nu"},
                    "image_rotation": 0, "image_flip": True, "instrument_geometry": instrument,
                },
            }, 0., 0., 0, "Direct beam")
            save_calibration_pair(fit, path, validation_angles=((0., 0.), (5., 1.), (10., 2.)))
            partner = paired_xu_calibration(path)
            # These are the legacy shapes. Future writers can add their record to normal saves.
            _write_json(path, native_record)
            _provenance(path).unlink()
            pins = _json(_provenance(partner))
            pins["pyfai_calibration"]["sha256"] = sha256(path.read_bytes()).hexdigest()
            _write_json(_provenance(partner), pins)
            assert paired_xu_calibration(path) == partner
        else:
            _write_json(path, _rough("Pilatus100k", quarter) if origin == "quarter-marker" else native_record)
            if origin == "primary-provenance":
                _write_json(_provenance(path), {"image_rotation": 0, "image_flip": True})
        page.set_field("project_root", str(tmp_path))
        if origin == "no-evidence":
            page.set_field("camera", "z+, x+")
        local = page._image_orientation()
        before = _notice(page)
        page.set_field("geometry_path", str(path))
        expected = quarter if origin == "quarter-marker" else native
        ambiguity = ("not record", "unverified", "unknown", "confirm", "uncertain")

        def condition():
            notice = _notice(page)
            uncertain = _added(before, notice, ambiguity)
            if origin == "no-evidence":
                return _added(before, notice, ("camera",)) and uncertain
            if origin == "primary-provenance":
                return uncertain and _added(before, notice, ("frame",)) and page._image_orientation() == expected
            return page._image_orientation() == expected

        _observed_after_selection(qapp, condition)
        actual = page._image_orientation()
        notice = _notice(page)
        print("legacy", origin, "camera", page._value("camera"), "effective turn/mirror",
              (actual.rotation, actual.flip_horizontal), "notice", repr(notice))
        if origin == "no-evidence":
            assert actual == local == ImageOrientation(rotation=270)
            assert condition(), "the carried local camera was presented without an uncertainty notice"
        else:
            assert actual == expected
            if origin == "primary-provenance":
                assert condition(), "numeric provenance must identify the unverified camera frame"
    finally:
        _dispose(page)


@pytest.mark.parametrize("problem", ["future-version", "contradictory-camera"])
def test_r5b_setup_aware_picker_refuses_and_keeps_prior_effective_values(qapp, tmp_path, problem):
    page = StitchPage(empty_host_services(_Status()))
    try:
        first = tmp_path / "first.json"
        _write_json(first, _rough("Pilatus100k"))
        rejected = tmp_path / "rejected.json"
        record = _rough("Pilatus300k", ImageOrientation(rotation=90))
        record["xdart_setup"] = {
            "version": 999 if problem == "future-version" else 1,
            "detector": {"model": "Pilatus300k", "raw_shape": [619, 487], "raw_pixel_m": [.000172, .000172],
                         "binning": [1, 1], "pyfai_orientation": 3},
            "camera": {"rows": "x-", "columns": "z+"} if problem == "contradictory-camera" else {
                "rows": "z-", "columns": "x-",
            },
            "instrument": InstrumentGeometry().to_record(),
            "source_motors": {"del_angle": "del", "nu_angle": "nu"},
            "raw_layout": None,
        }
        _write_json(rejected, record)
        page.set_field("project_root", str(tmp_path))
        # Before any calibration: the first file may carry its own camera notice, which a refusal can replace.
        before = _notice(page)
        page.set_field("geometry_path", str(first))
        _observed_after_selection(qapp, lambda: int(page._value("detector_cols")) == 487)
        keys = "camera", "detector_rows", "detector_cols", "source_motors"
        initially = tuple(page._value(key) for key in keys)
        page.set_field("geometry_path", str(rejected))
        needle = "version" if problem == "future-version" else "camera"

        def reported_refusal():
            notice = _notice(page)
            return _added(before, notice, (needle,)) and _added(before, notice, (
                "unsupported", "invalid", "refus", "disagree", "contradict", "mismatch",
            ))

        _observed_after_selection(qapp, reported_refusal)
        effective = tuple(page._value(key) for key in keys)
        print("reject", problem, "before", initially, "after", effective, "notice", repr(_notice(page)))
        assert (effective, reported_refusal()) == (initially, True)
    finally:
        _dispose(page)


def test_r4a_preframe_preview_requires_its_own_transform_after_current_fit(qapp, tmp_path):
    from dataclasses import replace
    import os
    from shutil import copy2

    from tests.core.test_stitch_operation import _native_form
    from tests.xdart.pages.test_stitch_page import _wait as wait_for_page

    configured = os.environ.get("XDART_TEST_DATA")
    data = Path(configured or "") / "stitching" / "GIXRD_Fatigue_Radha"
    stem = "LaB6_11p27keV_dist_p33m_scan7"
    if not configured or not (data / (stem + ".json")).is_file():
        pytest.skip("needs XDART_TEST_DATA with stitching/GIXRD_Fatigue_Radha")
    for suffix in ("", "_2"):
        for extension in (".json", ".json.provenance.json", ".xu.json", ".xu.json.provenance.json"):
            name = stem + suffix + extension
            copy2(data / name, tmp_path / name)
    old, current = (tmp_path / (stem + suffix + ".json") for suffix in ("", "_2"))
    form = _native_form(tmp_path, "multigeometry", scans="1")
    rows, columns = np.ogrid[:512, :1028]
    pockmarked = (10 + rows % 53 + columns % 37).astype("<i4")
    for raw in Path(form.image_dir).glob("*.raw"):
        pockmarked.tofile(raw)

    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(replace(form, detector_shape=(512, 1028), image_rotation=0))
        initial_turn = page._image_orientation().rotation
        before = _notice(page)  # before any calibration, so the contemporary fit's own notice cannot mask a change
        page.set_field("geometry_path", str(current))
        _observed_after_selection(qapp, lambda: page._image_orientation().rotation == 180)
        contemporary_turn = page._image_orientation().rotation
        print("known contemporary fit selected", "initial/effective turn", (initial_turn, contemporary_turn))
        # The release stays at 0. Exercise the unsafe inherited-180 state through the real camera row
        # before proceeding, without weakening the expectation that contemporary selection adopts it.
        if contemporary_turn != 180:
            page.set_field("camera", "x-, z+")
        page.set_field("geometry_path", str(old))
        turn_zero = re.compile(r"\b(?:turn(?: is)?\s+0\b|0\s*°)")

        def preframe_requirements():
            notice = _notice(page)
            return (
                _added(before, notice, ("pre-frame", "legacy", "older")) and _added(before, notice, ("confirm",)),
                len(turn_zero.findall(notice)) > len(turn_zero.findall(before)),
                _added(before, notice, ("recalibrat", "calibrate again")),
            )

        _observed_after_selection(qapp, lambda: all(preframe_requirements()))
        before_preview = (page._image_orientation().rotation, *preframe_requirements())
        print("known pre-frame fit selected after contemporary", "turn, confirm, suggested 0, recalibrate",
              before_preview)
        page.begin_preview()
        wait_for_page(page, qapp)
        after_preview = (page._owner.prepared is not None, _notice(page))
        print("known pre-frame Preview with no binding-specific confirmation", "prepared, notice", after_preview)
        assert (initial_turn, contemporary_turn) == (0, 180)
        assert all(before_preview[1:]), "the old fit must suggest turn 0 and name confirmation/recalibration"
        assert not after_preview[0], "Preview admitted the old fit under the other fit's camera"
    finally:
        _dispose(page)
