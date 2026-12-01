"""R9 admissions and RSM's physical GI geometry on a verified 17-2 calibration."""

from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest

from tests.core.test_calibration_setup_rows_core import _pair_pins
from xrd_tools.analysis.rsm_geometry_asset import (
    capture_rsm_calibration_geometry,
    lower_rsm_effective_geometry,
    rsm_effective_pixel_q_map,
)
from xrd_tools.analysis.rsm_gi import rsm_gi_normals, rsm_gi_rays
from xrd_tools.core.geometry.camera import DetectorCamera, stitch_orientation
from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
from xrd_tools.corrections.grazing import exit_angles_from_rays
from xrd_tools.integrate.calibration_setup import RawLayout, capture_setup_mask, read_calibration_setup
from xrd_tools.integrate.stitch_calibration import CalibrationFit, pair_validation_angles, save_calibration_pair
from xrd_tools.integrate.xu_stitch import XuPowderQProvider, resolve_xu_stitch_effective_geometry


_BEAMLINE_PINS = {
    ".json": "c32bdee44f200b25d0ebaf96c459f4140088a1cacc880b82c91c4f6d1eafea9a",
    ".json.provenance.json": "4160dedbeb00363a9fe8afa920d0bd7ad7ff4c98af57149274007ac2e69cd065",
    ".xu.json": "1904cbc1fd6096d661fefb5eccf2dac17421238fddf0e60943f9dd8d9093a8bc",
    ".xu.json.provenance.json": "d49c8e90fbe3ac5fa0fa6aef006e6403c24943ff3b9642e4cadfcb8b370c587d",
}


def real_setup_pair(project: Path) -> Path:
    """Preserve the measured detector and 17-2 senses, then transfer known nonzero fixture zeros."""
    configured = os.environ.get("XDART_TEST_DATA")
    if not configured:
        pytest.skip("XDART_TEST_DATA is not configured")
    candidates = Path(configured).glob("RSM/*/*_calib_270_mirror_inverted.json")
    source = next((path for path in candidates if sha256(path.read_bytes()).hexdigest() == _BEAMLINE_PINS[".json"]),
                  None)
    assert source is not None, "the pinned 17-2 paired calibration is unavailable"
    folder = project / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    beamline = folder / "beamline.json"
    for suffix, digest in _BEAMLINE_PINS.items():
        copy = beamline.with_suffix(suffix)
        copy2(source.with_suffix(suffix), copy)
        assert sha256(copy.read_bytes()).hexdigest() == digest
    assert read_calibration_setup(beamline, project, purpose="xu").partner_path == beamline.with_suffix(".xu.json")
    calibration = json.loads(beamline.read_text(encoding="utf-8"))
    provenance = json.loads(beamline.with_suffix(".json.provenance.json").read_text(encoding="utf-8"))
    zeros = {"nu": 0.75, "del": -0.4}
    for role, zero in zeros.items():
        offset = calibration["param_names"].index(f"{role}_offset")
        scale = calibration["param_names"].index(f"{role}_scale")
        calibration["param"][offset] = -calibration["param"][scale] * zero
    provenance["source_motors"] = {"nu_angle": "arm_nu", "del_angle": "arm_del"}
    provenance["motor_zeros_deg"] = zeros
    provenance["instrument_geometry"]["zeros"] = zeros
    provenance["instrument_geometry"]["motors"] = {
        "mu": "sample_mu", "eta": "sample_eta", "chi": "sample_chi", "phi": "sample_phi",
        "nu": "arm_nu", "del": "arm_del",
    }
    mask = np.zeros((195, 487), dtype=bool)
    mask[30, 130] = True
    np.save(project / "mask.npy", mask)
    fit = CalibrationFit("multigeometry", {"calibration": calibration, "provenance": provenance},
                         0.0, 0.0, 0, "17-2 measured detector with test motor zeros")
    angles = pair_validation_angles(fit, domain={"del": [-31., 31.], "nu": [-35., 35.]}, grid=3)
    target = folder / "experiment-a.json"
    saved = save_calibration_pair(fit, target, validation_angles=angles, project_root=project,
                                  raw_layout=RawLayout(">i4", 8), mask=capture_setup_mask("mask.npy", project))
    assert saved.xu_path, saved.xu_refusal
    assert saved.xu_transfer["max_abs_dq_A^-1"] <= 1e-8
    return target


def test_r9_preserves_the_17_2_partner_and_its_physical_gi_geometry(tmp_path):
    """P. Verified primary and direct XU retain the mirror, zeros, camera, and signed horizon."""
    primary = real_setup_pair(tmp_path)
    setup = read_calibration_setup(primary, tmp_path, purpose="xu")
    assert setup.camera == DetectorCamera("z-", "x-")
    assert setup.detector.raw_shape == (195, 487)
    assert setup.instrument.reversed_circles == ("mu", "chi", "phi", "nu")
    assert setup.source_motors == (("del", "arm_del"), ("nu", "arm_nu"))
    assert setup.mask.sha256 == "9ebedd1c4d11e83e470d7cc3ddbcfa62fb05e90d55bf8258058e5ac92e0f7486"
    receipt = capture_rsm_calibration_geometry(primary, project_root=tmp_path)
    direct = capture_rsm_calibration_geometry(setup.partner_path, project_root=tmp_path)
    effective = lower_rsm_effective_geometry(receipt)
    direct_effective = lower_rsm_effective_geometry(direct)
    camera = stitch_orientation(setup.camera)
    observed = (
        effective.mirror, effective.angle_offsets, effective.area_mount, effective.energy_offset_eV,
        effective.diffractometer_projection.sample_circles, effective.diffractometer_projection.detector_circles,
    )
    print("R9 verified paired geometry:", observed)
    assert effective.mirror and direct_effective.mirror
    assert effective.angle_offsets == direct_effective.angle_offsets == pytest.approx((0, 0, 0, 0, 0.75, -0.4))
    assert effective.area_mount == direct_effective.area_mount == (0., 0., 270.)
    assert effective.energy_offset_eV == direct_effective.energy_offset_eV == 0.
    assert effective.diffractometer_projection.sample_circles == ("x-", "z-", "y-", "z+")
    assert effective.diffractometer_projection.detector_circles == ("x-", "z-")
    mapper = rsm_effective_pixel_q_map(effective)
    pose = tuple(np.array([angle]) for angle in (-1.2, 0.35, 88.0, 3.3))
    normal = rsm_gi_normals(mapper, pose)[0]
    np.testing.assert_allclose(normal, (-0.9993721806259555, 0.0053726743702187905, 0.035019693902637455),
                               rtol=0, atol=1e-12)
    acquisition = receipt.calibration.projection.value["acquisition"]
    nu, delta = 1.5, 0.35
    with xu_runtime_session() as session:
        provider = XuPowderQProvider(resolve_xu_stitch_effective_geometry(receipt.calibration, session), acquisition)
        with provider.frame(nu=nu, del_=delta) as lease:
            reference = np.array(lease.scattered_rays(acquisition["xu_mapping_wavelength_A"], (0., 1., 0.)))
        rays = rsm_gi_rays(mapper, (np.array([nu]), np.array([delta])),
                           acquisition["energy_eV"], runtime_session=session)[0]
    turns = np.stack([camera.apply(rays[..., axis]) for axis in range(3)], axis=-1)
    parity = float(np.max(np.abs(turns - reference)))
    near = ((193, 294), (17, 289))
    exits = exit_angles_from_rays(rays, normal)
    incorrect = exit_angles_from_rays(rays * (1., 1., -1.), normal)
    print("R9 M2 normal:", normal.tolist(), "ray difference:", parity, "near horizon:",
          [(pixel, float(exits[pixel]), float(incorrect[pixel])) for pixel in near])
    assert parity < 1e-9
    np.testing.assert_allclose([exits[pixel] for pixel in near], (-9.975442123736574e-05, 9.998880902209517e-05),
                               rtol=0, atol=1e-12)
    assert incorrect[near[0]] > 0


def test_r9_rsm_refuses_disagreement_between_recorded_instrument_and_partner_motor(tmp_path):
    """F. Both files keep valid digests, but the native instrument and XU arm name nu differently."""
    primary = real_setup_pair(tmp_path)
    record = json.loads(primary.read_text(encoding="utf-8"))
    authored = record["xdart_setup"]
    authored["instrument"]["motors"]["nu"] = "other_nu"
    authored["source_motors"]["nu_angle"] = "other_nu"
    primary.write_text(json.dumps(record), encoding="utf-8")
    pins = primary.with_suffix(".xu.json.provenance.json")
    provenance = json.loads(pins.read_text(encoding="utf-8"))
    provenance["pyfai_calibration"]["sha256"] = sha256(primary.read_bytes()).hexdigest()
    pins.write_text(json.dumps(provenance), encoding="utf-8")
    partner = _pair_pins(primary)
    installed = json.loads(partner.read_bytes())
    actual_aliases = (authored["instrument"]["motors"]["nu"], installed["acquisition"]["source_motors"]["nu"])
    print("R9 verified pair with instrument and partner nu:", actual_aliases, "partner:", partner.name)
    assert actual_aliases == ("other_nu", "arm_nu")
    refusal = ""
    try:
        admitted = capture_rsm_calibration_geometry(primary, project_root=tmp_path)
    except ValueError as error:
        refusal = str(error)
        print("R9 RSM capture refused:", refusal)
    else:
        print("R9 RSM capture admitted:", admitted.calibration.projection.value["acquisition"]["source_motors"])
    assert "nu" in refusal and "other_nu" in refusal and "arm_nu" in refusal, refusal
