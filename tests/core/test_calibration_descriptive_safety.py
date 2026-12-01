"""Preserve existing scientific bindings throughout descriptive calibration publication."""

from dataclasses import replace
import json
import os
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest

from tests.core.test_calibration_setup_rows_core import INSTRUMENT, MOTORS, PAIR_ANGLES, QUARTER
from tests.core.test_stitch_operation import _native_form
from tests.core.test_turned_detector import _rough
from xrd_tools.analysis.stitch_values import bind_stitch_form_assets
from xrd_tools.integrate.calibration_setup import capture_setup_mask, read_calibration_setup, save_descriptive_calibration
from xrd_tools.integrate.stitch_calibration import CalibrationFit, save_calibration_pair


@pytest.fixture
def masked_fit(tmp_path):
    mask = tmp_path / "mask.npy"
    pixels = np.zeros((195, 487), dtype=bool)
    pixels[7, 19] = True
    np.save(mask, pixels)
    primary = tmp_path / "original.json"
    fit = CalibrationFit("multigeometry", {
        "calibration": _rough("Pilatus100k", QUARTER),
        "provenance": {
            "calibration_kind": "direct_beam_not_ring_fitted", "frames": [],
            "source_motors": dict(MOTORS), "image_rotation": 90, "instrument_geometry": INSTRUMENT,
        },
    }, 0., 0., 0, "Direct beam")
    save_calibration_pair(fit, primary, validation_angles=PAIR_ANGLES, mask=capture_setup_mask(mask, tmp_path))
    return primary, mask, pixels


@pytest.mark.parametrize("timing", ["before-save", "after-staging"])
def test_descriptive_copy_rechecks_inherited_mask_before_publication(tmp_path, masked_fit, monkeypatch, timing):
    import xrd_tools.analysis.stitch_operation as operation

    source, mask, pixels = masked_fit
    accepted = read_calibration_setup(source, tmp_path)
    pixels[7, 19] = False
    if timing == "after-staging":
        capture = operation.capture_stitch_geometry

        def capture_then_change_mask(request):
            receipt = capture(request)
            np.save(mask, pixels)
            return receipt

        monkeypatch.setattr(operation, "capture_stitch_geometry", capture_then_change_mask)
    else:
        np.save(mask, pixels)
    target = tmp_path / "stale.json"
    with pytest.raises(ValueError, match=r"Calibration mask mask\.npy unavailable"):
        save_descriptive_calibration(source, target, project_root=tmp_path, expected_identity=accepted.identity)
    assert not tuple(tmp_path.glob("stale.*"))
    copied = tmp_path / "without-mask.json"
    save_descriptive_calibration(source, copied, project_root=tmp_path, expected_identity=accepted.identity,
                                 mask_path=None)
    assert read_calibration_setup(copied, tmp_path).mask is None


def test_descriptive_copy_publishes_complete_files_without_replacing_a_racing_target(
    tmp_path, masked_fit, monkeypatch,
):
    source, _mask, _pixels = masked_fit
    target = tmp_path / "collision.json"
    contended = []
    link = os.link

    def race(staged, destination):
        if destination == target:
            assert json.loads(staged.read_bytes())["xdart_setup"]["version"] == 1
            assert not destination.exists()
            destination.write_bytes(b"other writer")
            contended.append(destination)
        link(staged, destination)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(FileExistsError):
        save_descriptive_calibration(source, target, project_root=tmp_path)
    assert contended == [target] and target.read_bytes() == b"other writer"
    assert tuple(tmp_path.glob("collision.*")) == (target,)


@pytest.mark.parametrize("motor", ["nu", "eta"])
def test_captured_and_copied_roles_cannot_borrow_another_circle_motor(tmp_path, motor):
    data = os.environ.get("XDART_TEST_DATA")
    original = Path(data or "") / "calibration" / "pilatus100k_270cw" / "LaB6_scan7.json"
    if not data or not original.is_file():
        pytest.skip("needs XDART_TEST_DATA with calibration/pilatus100k_270cw/LaB6_scan7.json")
    base = tmp_path / "calibration"
    base.mkdir()
    for member in original.parent.glob(f"{original.stem}.*"):
        copy2(member, base / member.name)
    source = base / original.name
    form = _native_form(tmp_path, "multigeometry", scans="1")
    mapping = (("del_angle", motor), ("nu_angle", "del" if motor == "nu" else "nu"))
    with pytest.raises(ValueError, match="already belongs to another calibrated circle"):
        bind_stitch_form_assets(replace(form, geometry_path=str(source), source_motors=mapping, image_rotation=90))
    target = base / "invalid.json"
    with pytest.raises(ValueError, match="already belongs to another calibrated circle"):
        save_descriptive_calibration(source, target, project_root=tmp_path, source_motors=mapping)
    assert not tuple(base.glob("invalid.*"))

    instrument = read_calibration_setup(source, tmp_path).instrument
    names = dict(instrument.motors)
    names["eta"] = "phi" if motor == "eta" else motor
    with pytest.raises(ValueError, match="already belongs to another calibrated circle"):
        save_descriptive_calibration(source, target, project_root=tmp_path,
                                     instrument=replace(instrument, motors=tuple(names.items())))
    assert not tuple(base.glob("invalid.*"))
