from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_calibration_setup_rows_core import _copied_preframe_data
from tests.core.test_stitch_operation import _native_form
from xrd_tools.analysis.stitch_values import (
    StitchToolPreflightRefused,
    bind_stitch_form_assets,
    prepare_stitch_tool,
)
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.integrate.calibration_setup import read_calibration_setup


@pytest.fixture
def current_hzo_form(tmp_path):
    _copied_preframe_data(tmp_path)
    form = _native_form(tmp_path, "multigeometry", scans="1")
    calibration = tmp_path / "LaB6_11p27keV_dist_p33m_scan7_2.json"
    setup = read_calibration_setup(calibration, tmp_path)
    assert setup.origins["camera"] == "partner" and not setup.preframe
    assert setup.native_orientation == ImageOrientation(rotation=180)
    shape = (512, 1028)
    assert setup.detector.raw_shape == shape
    rows, columns = np.ogrid[:shape[0], :shape[1]]
    pixels = (10 + rows % 53 + columns % 37).astype("<i4")
    for image in Path(form.image_dir).glob("sample_scan1_*.raw"):
        pixels.tofile(image)
    return replace(form, geometry_path=calibration, detector_shape=shape, image_rotation=180,
                   expected_calibration_assets=setup.content_identity)


@pytest.mark.parametrize("consume", (prepare_stitch_tool, bind_stitch_form_assets), ids=("preview", "bind-live-export"))
def test_verified_contemporary_partner_refuses_the_wrong_native_camera(current_hzo_form, consume):
    admitted = consume(current_hzo_form)
    assert admitted is not None
    different_camera = replace(current_hzo_form, image_rotation=0)
    with pytest.raises(StitchToolPreflightRefused) as rejected:
        consume(different_camera)
    assert rejected.value.code == "GEOMETRY_CAMERA_MISMATCH"
    assert "Calibration camera: upright. Selected camera: 180° CW." in str(rejected.value)
    assert "Advanced ▸ Camera orientation, select upright, or calibrate" in str(rejected.value)


def test_preframe_and_unbound_native_preserve_the_selected_turn(current_hzo_form, tmp_path):
    old = tmp_path / "LaB6_11p27keV_dist_p33m_scan7.json"
    setup = read_calibration_setup(old, tmp_path)
    assert setup.preframe and setup.camera is None
    fixed_legacy_turn = replace(current_hzo_form, geometry_path=old, image_rotation=0,
                                expected_calibration_assets=setup.content_identity)
    historical = replace(current_hzo_form, image_rotation=0, expected_calibration_assets=())
    for form in (fixed_legacy_turn, historical):
        prepared = prepare_stitch_tool(form)
        assert prepared.requests[0].plan.geometry.request.image_rotation == 0
