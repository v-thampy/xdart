"""RSM calibration application, settings migration, mask custody and Live rows."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from tests.core.test_turned_detector import _pair
from tests.xdart.pages.live_per_scan_support import start_live, wait_until
from tests.xdart.pages.live_preview_support import disable_preview
from tests.xdart.pages.test_calibration_setup_rows_gui import _typed_calibration
from tests.xdart.pages.test_calibration_setup_rows_legacy_gui import _added
from tests.xdart.pages.test_calibration_setup_rows_live_replay import _pin_pair
from tests.xdart.pages.test_live_per_scan_native import _stop_live, _ticks
from tests.xdart.pages.test_rsm_page import (
    _close, _page, _spec_file, _spec_scan, _synthetic_source, _wait, qapp,  # noqa: F401
)
from tests.xdart.pages.test_rsm_page_gi import _set_row
from tests.xdart.scattering.test_stitch_calibration_fit_dialog import _wait as _wait_calibration
from xdart.gui.pages.values import ActionCompleted, ActionRefused
from xdart.gui.tabs.scattering.controls_inventory import THRESHOLD_ENABLED
from xrd_tools.analysis.xu_stitch_calibration import _canonical_bytes
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.core.geometry.camera import stitch_camera
from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu
from xrd_tools.io.analysis_artifact import read_analysis_artifact


_SHAPE = (195, 487)
_LAYOUT = ("uint16", 8)
_DRAFT = ("float32", 27)
_RELATIVE = "calibration/selected.json"


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _mask(root, *, name="authored", pixel=(7, 19)):
    path = root / "masks" / f"{name}.npy"
    path.parent.mkdir(exist_ok=True)
    data = np.zeros(_SHAPE, dtype=bool)
    data[pixel] = True
    np.save(path, data)
    return path


def _write_setup(primary, setup):
    partner = primary.with_name(f"{primary.stem}.xu.json")
    record = json.loads(primary.read_bytes())
    record["xdart_setup"] = setup
    primary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    _pin_pair(primary, partner)


def _fixture(root, *, name="selected", rotation=90, dtype=">u2", header=8, mask=None, invalid=None):
    folder = root / "calibration"
    folder.mkdir(exist_ok=True)
    orientation = ImageOrientation(rotation=rotation)
    _pair(folder, "Pilatus100k", orientation, name=name)
    primary = folder / f"{name}.json"
    camera = stitch_camera(orientation)
    setup = {
        "version": 999 if invalid == "version" else 1,
        "detector": {"model": "Pilatus100k", "raw_shape": list(_SHAPE), "raw_pixel_m": [.000172, .000172],
                     "binning": [1, 1], "pyfai_orientation": 3},
        "camera": {"rows": camera.rows if invalid != "camera" else "x-",
                   "columns": camera.columns if invalid != "camera" else "z+"},
        "raw_layout": {"dtype": dtype, "header_bytes": header},
    }
    if mask is not None:
        setup["mask"] = {"base": "project", "path": rf"masks\{mask.name}", "sha256": _digest(mask)}
    _write_setup(primary, setup)
    return primary


def _decoder(page):
    return (int(page._value("adv_rows")), int(page._value("adv_columns")),
            str(page._value("adv_dtype")), int(page._value("adv_header")))


def _layout(page):
    rows, cols, dtype, header = _decoder(page)
    return rows, cols, np.dtype(dtype).name, header


def _source(page, root):
    page.set_field("project_root", str(root))
    page.set_sources(["source/RSM_synth"])
    for key, value in (("scan", "1"), ("image_dir", "source/images"), ("adv_dtype", "uint16"),
                       ("normalization", "None"), ("offset", "0"), ("hot_pixels", "Off"),
                       ("dead_pixels", "Off")):
        page.set_field(key, value)
    page._threshold_edited(THRESHOLD_ENABLED, False)


def _idle(page, qapp):
    _wait(page, qapp, lambda: not page.active() and page._resolving is None)


def _preview(page, qapp):
    page.begin_preview()
    _idle(page, qapp)
    return page._owner.prepared if page._prepared_fingerprint is not None else None


def _runtime_camera(prepared):
    if prepared is None:
        return None
    geometry = prepared.request.plan.effective_geometry
    orientation = geometry.image_orientation
    return tuple(geometry.diffractometer_projection.camera), orientation.rotation, orientation.flip_horizontal


def _status(page):
    return page.run_bar.readinessLabel.full_text()


def _notice(page):
    fields = ("geometry_path", "adv_rows", "adv_columns", "adv_dtype", "adv_header", "mask_path")
    return (" ".join(page._rows[key].toolTip() + " " + page._rows[key].editor.toolTip() for key in fields)
            + " " + page.run_bar.readinessLabel.toolTip() + " " + _status(page))


def _mask_binding(prepared):
    if prepared is None:
        return False, None, None
    bound = prepared.request.plan.corrections
    receipt = None if bound is None else bound.mask_receipt
    return True, Path(receipt.resolved_path) if receipt else None, receipt.sha256 if receipt else None


def _output_mask(path):
    if not path.is_file():
        return False, None
    payload = read_analysis_artifact(path)
    detail = json.loads(payload.provenance_json)["plan"].get("frame_corrections", {})
    mask = detail.get("mask")
    return True, None if mask is None else mask["sha256"]


def _load(page, path, fields):
    document = {"kind": "xdart-rsm-settings", "version": 2, "fields": fields}
    path.write_text(json.dumps(document), encoding="utf-8")
    page._settings_path_chooser = lambda _action, _start: str(path)
    return page.load()


def test_r1a_picker_and_typed_calibration_apply_supported_raw_controls(qapp, tmp_path, monkeypatch):
    picker = _fixture(tmp_path, name="picker")
    typed = _fixture(tmp_path, name="typed", dtype="<f4", header=16)
    page = _page(qapp)
    try:
        page.set_field("project_root", str(tmp_path))
        for key, value in (("adv_rows", "512"), ("adv_columns", "1028"),
                           ("adv_dtype", "int32"), ("adv_header", "0")):
            page.set_field(key, value)
        before = _notice(page).casefold()
        print(f"R1a wrong initial decoder {_decoder(page)!r}")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(picker), ""))
        page._rows["geometry_path"].browse_button.click()
        _idle(page, qapp)
        picked = (Path(page._value("geometry_path")).name, _layout(page), np.dtype(page._value("adv_dtype")).byteorder)
        print(f"R1a picker {picked!r}")
        _typed_calibration(page, "calibration/typed.json")
        _idle(page, qapp)
        entered = (page._value("geometry_path"), _layout(page))
        notice = _notice(page)
        origin = _added(before, notice.casefold(), ("from calibration", "authored", "recorded default"))
        print(f"R1a typed/notice {entered!r}, {origin!r}, {notice!r}")
    finally:
        _close(page, qapp)

    assert (picked, entered, origin) == (
        (picker.name, (*_SHAPE, *_LAYOUT), ">"),
        ("calibration/typed.json", (*_SHAPE, "float32", 16)),
        True,
    )


def test_r2b_old_settings_new_identity_settings_and_same_stat_changed_companion(qapp, tmp_path):
    first = _fixture(tmp_path, name="initial", dtype="<f4", header=16)
    chosen = _fixture(tmp_path)
    partner_provenance = chosen.with_name("selected.xu.json.provenance.json")
    content = partner_provenance.read_bytes().rstrip()
    companion_one = content[:-1] + b', "fixture_note": "one"}'
    companion_two = companion_one.replace(b'"one"', b'"two"')
    partner_provenance.write_bytes(companion_one)
    stamp = partner_provenance.stat()
    page, restored = _page(qapp), _page(qapp)
    try:
        page.set_field("project_root", str(tmp_path))
        page.set_field("geometry_path", str(first))
        _idle(page, qapp)
        print(f"R2b initial {Path(page._value('geometry_path')).name!r}, {_layout(page)!r}")
        outcome = _load(page, tmp_path / "older.json", {"geometry_path": _RELATIVE, "adv_dtype": _DRAFT[0],
                                                        "adv_header": str(_DRAFT[1])})
        _idle(page, qapp)
        adopted = (outcome == ActionCompleted("rsm-settings-loaded"), page._value("geometry_path"), _layout(page))
        print(f"R2b identity-less older restore {adopted!r}")

        for key, value in (("adv_rows", "194"), ("adv_dtype", _DRAFT[0]), ("adv_header", str(_DRAFT[1]))):
            page.set_field(key, value)
        _preview(page, qapp)
        unchanged = (_layout(page), _status(page))
        print(f"R2b unchanged Preview {unchanged!r}")
        partial = _load(page, tmp_path / "partial.json", {"grid_h": "12"})
        merged = (partial == ActionCompleted("rsm-settings-loaded"), page._value("geometry_path"),
                  _layout(page), page._value("grid_h"))
        print(f"R2b partial merge {merged!r}")
        saved = json.loads(json.dumps(page.settings()))
        restored.apply_settings(saved)
        _idle(restored, qapp)
        matching = (_layout(restored), restored._value("geometry_path"))
        print(f"R2b matching settings round trip {matching!r}")

        refused = _load(page, tmp_path / "invalid.json", {"geometry_path": "", "source_kind": "Bad format"})
        rolled_back = (type(refused) is ActionRefused, getattr(refused, "reason", ""), page.settings() == saved)
        print(f"R2b failed settings rollback {rolled_back!r}")

        partner_provenance.write_bytes(companion_two)
        os.utime(partner_provenance, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        after = partner_provenance.stat()
        replacement = (stamp.st_size == after.st_size, stamp.st_mtime_ns == after.st_mtime_ns,
                       companion_one != companion_two)
        _preview(page, qapp)
        changed = (_layout(page), _status(page))
        print(f"R2b same-stat companion replacement {replacement!r}, next Preview {changed!r}")
    finally:
        _close(page, qapp)
        _close(restored, qapp)

    draft = (194, 487, *_DRAFT)
    applied = (*_SHAPE, *_LAYOUT)
    assert replacement == (True, True, True)
    assert (adopted, unchanged[0], merged, matching, rolled_back, changed[0]) == (
        (True, _RELATIVE, applied), draft, (True, _RELATIVE, draft, "12"),
        (draft, _RELATIVE), (True, "Source: 'Bad format' is not one of its choices", True), applied,
    )


@pytest.mark.parametrize("problem", ["version", "camera"])
def test_r5b_bad_setup_refuses_rsm_capture_without_adopting_partial_fields(qapp, tmp_path, problem):
    _synthetic_source(tmp_path, full=True)
    first = _fixture(tmp_path, name="initial")
    invalid = _fixture(tmp_path, name="rejected", invalid=problem, dtype="<f4", header=16, rotation=270)
    page = _page(qapp)
    try:
        _source(page, tmp_path)
        before = _notice(page).casefold()
        page.set_field("geometry_path", str(first))
        baseline = _preview(page, qapp)
        print(f"R5b {problem} control Preview {baseline is not None!r}, {_layout(page)!r}, {_status(page)!r}")
        page.set_field("adv_header", "27")
        effective = _decoder(page)
        _typed_calibration(page, invalid)
        _idle(page, qapp)
        chosen = (_decoder(page), _notice(page))
        print(f"R5b {problem} selection {chosen!r}")
        rejected = _preview(page, qapp)
        after = (rejected is None, _decoder(page), _notice(page))
        refusal = _added(before, after[2].casefold(), (problem,)) and any(
            word in after[2].casefold() for word in ("unsupported", "invalid", "refus", "disagree", "mismatch"))
        print(f"R5b {problem} Preview {after!r}, reports bad setup={refusal!r}")
    finally:
        _close(page, qapp)

    assert baseline is not None
    assert (chosen[0], after[:2], refusal) == (effective, (True, effective), True)


def test_r6_linked_calibrate_keeps_staged_source_and_same_file_draft(qapp, tmp_path):
    source = _synthetic_source(tmp_path, full=True)
    first = _fixture(tmp_path, name="first")
    second = _fixture(tmp_path, name="second", rotation=270)
    page = _page(qapp)
    try:
        _source(page, tmp_path)
        _typed_calibration(page, first.relative_to(tmp_path))
        initial = _preview(page, qapp)
        page.calibrate_button.click()
        dialog = page._calibration_dialog
        _wait_calibration(dialog)
        first_link = (_runtime_camera(initial), Path(dialog._text("refine_seed_path")).name,
                      tuple(dialog.camera.value().to_xu()), dialog._text("beam_detector"))
        print(f"R6 first link {first_link!r}")
        for key, value in (("source", str(source)), ("images", str(source.parent / "images")),
                           ("stem", "RSM_synth_scan1_"), ("scan", "1"), ("rms", ".023")):
            dialog._set_field_text(key, value)
        _wait_calibration(dialog)
        dialog.list_button.click()
        _wait_calibration(dialog)
        dialog.prepare_button.click()
        _wait_calibration(dialog)
        staged = tuple(frame.identity for frame in dialog.frames)
        print(f"R6 staged frames {len(staged)!r}, {dialog.status.text()!r}")

        _typed_calibration(page, second.relative_to(tmp_path))
        _wait_calibration(dialog)
        later = _preview(page, qapp)
        second_link = (_runtime_camera(later), Path(dialog._text("refine_seed_path")).name,
                       tuple(dialog.camera.value().to_xu()), dialog._text("beam_detector"),
                       Path(dialog._text("source")).name, dialog._text("rms"),
                       len(staged), staged == tuple(frame.identity for frame in dialog.frames))
        print(f"R6 second link {second_link!r}")
        dialog._set_field_text("rough_distance", "901")
        dialog.hide()
        page.calibrate_button.click()
        _wait_calibration(dialog)
        repeated = (page._calibration_dialog is dialog, dialog._text("rough_distance"),
                    Path(dialog._text("source")).name, dialog._text("rms"))
        dialog._set_field_text("refine_seed_path", str(first))
        qapp.processEvents()
        independent = (Path(dialog._text("refine_seed_path")).name, dialog._text("rough_distance"),
                       Path(page._value("geometry_path")).name)
        print(f"R6 same-file and independent Refine seed {repeated!r}, {independent!r}")
        dialog.hide()
    finally:
        _close(page, qapp)

    assert (first_link, second_link, repeated, independent) == (
        ((("z-", "x-"), 0, False), "first.json", ("z-", "x-"), "Pilatus100k"),
        ((("z+", "x+"), 0, False), "second.json", ("z+", "x+"), "Pilatus100k", "RSM_synth", ".023", 2, True),
        (True, "901", "RSM_synth", ".023"), ("first.json", "901", "second.json"),
    )


def test_r7_project_relative_mask_rebinds_and_can_be_replaced_or_removed(qapp, tmp_path):
    first, second = (tmp_path / root for root in ("first", "second"))
    for root in (first, second):
        root.mkdir()
        _synthetic_source(root, full=True)
    mask_a = _mask(first)
    mask_b = _mask(second, pixel=(8, 21))
    override = _mask(second, name="explicit", pixel=(12, 16))
    for root, mask in ((first, mask_a), (second, mask_b)):
        _fixture(root, mask=mask)
    _fixture(second, name="remasked", mask=mask_b)
    _fixture(second, name="unmasked")
    page = _page(qapp)
    try:
        _source(page, first)
        for key in ("grid_h", "grid_k", "grid_l"):
            page.set_field(key, "12")
        before = _notice(page).casefold()
        _typed_calibration(page, _RELATIVE)
        in_a = _preview(page, qapp)
        a = (_mask_binding(in_a), _status(page))
        print(f"R7 first Project {a!r}")

        _set_row(page._rows["project_root"], str(second))
        in_b = _preview(page, qapp)
        b = (page._value("geometry_path"), _mask_binding(in_b), _status(page))
        output = None if in_b is None else Path(in_b.form.output_path)
        page.begin_run()
        _idle(page, qapp)
        run = (False, None) if output is None else _output_mask(output)
        print(f"R7 second Project {b!r}; Run {run!r}, {_status(page)!r}")

        mask_digest = _digest(mask_b)
        mask_bytes = mask_b.read_bytes()
        mask_b.unlink()
        missing = (_preview(page, qapp) is None, _notice(page))
        named = _added(before, missing[1].casefold(), ("authored.npy", "calibration mask", "recorded mask"))
        print(f"R7 missing mask {missing!r}, named={named!r}")

        page.set_field("mask_path", str(override))
        override_binding = _mask_binding(_preview(page, qapp))
        print(f"R7 explicit replacement {override_binding!r}, {_status(page)!r}")
        mask_b.write_bytes(mask_bytes)
        _typed_calibration(page, "calibration/remasked.json")
        override_after_load = _mask_binding(_preview(page, qapp))
        print(f"R7 explicit replacement after a new masked calibration {override_after_load!r}, {_status(page)!r}")
        page.set_field("mask_path", "")
        removed_binding = _mask_binding(_preview(page, qapp))
        print(f"R7 explicit removal {removed_binding!r}, {_status(page)!r}")
        _typed_calibration(page, _RELATIVE)
        reapplied = _mask_binding(_preview(page, qapp))
        print(f"R7 applied mask before the unmasked calibration {reapplied!r}, {_status(page)!r}")
        _typed_calibration(page, "calibration/unmasked.json")
        withdrawn = _mask_binding(_preview(page, qapp))
        print(f"R7 different calibration without mask {withdrawn!r}, {_status(page)!r}")
    finally:
        _close(page, qapp)

    assert (a[0], b[:2], run, missing[0], named, override_binding, override_after_load,
            removed_binding, reapplied, withdrawn) == (
        (True, mask_a.resolve(), _digest(mask_a)),
        (_RELATIVE, (True, mask_b.resolve(), mask_digest)),
        (True, mask_digest), True, True, (True, override.resolve(), _digest(override)),
        (True, override.resolve(), _digest(override)), (True, None, None),
        (True, mask_b.resolve(), mask_digest), (True, None, None),
    )


def _live_provenance(path):
    if path.is_file():
        return json.loads(read_analysis_artifact(path).provenance_json)
    return {}


def _live_binding(path):
    asset = _live_provenance(path).get("asset", {})
    return asset.get("primary_sha256"), asset.get("raw_sha256"), _output_mask(path)[1]


@pytest.mark.parametrize("asset", ["primary", "partner", "mask"])
def test_r8_live_does_not_admit_later_calibration_or_mask_bytes(qapp, tmp_path, asset):
    spec = _synthetic_source(tmp_path, full=True)
    mask = _mask(tmp_path)
    primary = _fixture(tmp_path, mask=mask)
    partner = primary.with_name("selected.xu.json")
    first, second = (tmp_path / "live" / f"source-RSM_synth-{scan}_rsm.nexus" for scan in (1, 2))
    page = _page(qapp)
    page.show()
    try:
        _source(page, tmp_path)
        page.set_field("geometry_path", _RELATIVE)
        page.set_field("mask_path", str(mask))
        page.set_field("output_path", str(first.parent))
        for key in ("grid_h", "grid_k", "grid_l"):
            page.set_field(key, "12")
        selected = _preview(page, qapp)
        preview_asset = {} if selected is None else selected.request.provenance["asset"]
        preview = (preview_asset.get("primary_sha256"), preview_asset.get("raw_sha256"), _mask_binding(selected)[2])
        print(f"R8 {asset} Preview {preview!r}")
        watched_path = {"primary": primary, "partner": partner, "mask": mask}[asset]
        before_binding = tuple(_digest(path) for path in (primary, partner, mask))
        before_asset = _digest(watched_path)
        _spec_file(spec, [_spec_scan(1, 10)])
        page.set_field("scan", "1,2")
        disable_preview(page)
        watcher = start_live(page)
        _ticks(page, qapp, 3)
        wait_until(qapp, lambda: first.is_file() and not page._owner.busy)
        first_binding = _live_binding(first)
        first_digest = _digest(first)
        before = (_decoder(page), page._value("geometry_path"), page._value("mask_path"))
        print(f"R8 {asset} first Live {first_binding!r}, same as Preview={first_binding == preview!r}")

        if asset == "mask":
            _mask(tmp_path, pixel=(8, 21))
        elif asset == "primary":
            primary.write_bytes(primary.read_bytes() + b"\n")
            _pin_pair(primary, partner)
        else:
            updated, _ = transfer_arm_to_xu(json.loads(primary.read_bytes()), image_rotation=90,
                                            validation_angles=[(0., 0.), (12., 0.), (24., 4.)])
            partner.write_bytes(_canonical_bytes(updated))
            _pin_pair(primary, partner)
        changed_bytes = _digest(watched_path) != before_asset
        print(f"R8 {asset} mutation changed bytes={changed_bytes!r}")
        _spec_file(spec, [_spec_scan(1, 10), _spec_scan(2, 11)])
        _ticks(page, qapp, 3)
        wait_until(qapp, lambda: (second.is_file() or bool(watcher._refusals)) and not page._owner.busy)
        retained = not second.exists()
        reason = " ".join(row.reason for row in watcher._refusals.values())
        same_form = (_decoder(page), page._value("geometry_path"), page._value("mask_path")) == before
        second_binding = _live_binding(second)
        frozen = not retained and None not in second_binding and second_binding == preview
        print(f"R8 {asset} in-session second absent={retained!r}, refusal={reason!r}, "
              f"form unchanged={same_form!r}, first bytes unchanged={_digest(first) == first_digest!r}, "
              f"second binding={second_binding!r}, proves frozen binding={frozen!r}")
        first_unchanged = _digest(first) == first_digest
        _stop_live(qapp, page)

        if asset == "mask":
            setup = json.loads(primary.read_bytes())["xdart_setup"]
            setup["mask"]["sha256"] = _digest(mask)
            _write_setup(primary, setup)
        restart = tmp_path / "restart" / second.name
        page.set_field("output_path", str(restart.parent))
        page.set_field("scan", "2")
        page.run_bar.set_write_mode("Overwrite")
        page._write_mode_changed()
        watcher = start_live(page)
        _ticks(page, qapp, 3)
        wait_until(qapp, lambda: restart.is_file() and not page._owner.busy)
        rebound = _live_binding(restart)
        after_binding = tuple(_digest(path) for path in (primary, partner, mask))
        print(f"R8 {asset} restart {rebound!r}; expected {after_binding!r}")
        _stop_live(qapp, page)
        stopped = not watcher.busy and not page.active()
        print(f"R8 {asset} stopped cleanly={stopped!r}")
    finally:
        _close(page, qapp)

    named = any(word in reason.casefold() for word in {
        "primary": ("calibration", "geometry", "primary"),
        "partner": ("calibration", "geometry", "partner", "xrayutilities"),
        "mask": ("mask",),
    }[asset])
    assert changed_bytes
    index = ("primary", "partner", "mask").index(asset)
    assert retained and named or frozen, (
        f"second scan neither held {asset} nor proved its frozen binding: "
        f"{asset} Preview={preview[index]!r}, second={second_binding[index]!r}, named hold={retained and named!r}"
    )
    assert (preview, first_binding, same_form, first_unchanged, rebound, stopped) == (
        before_binding, before_binding, True, True, after_binding, True,
    )
