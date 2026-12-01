"""Calibration setup writer, released-reader compatibility and legacy frame oracles."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest
from pyFAI.goniometer import Goniometer

from tests.core.test_stitch_operation import _source_receipt
from tests.core.test_turned_detector import _rough, _turned_guided, _turned_ring_scan
from xrd_tools.analysis.module_transaction import MetadataColumnSelector, ModuleOutputRequest
from xrd_tools.analysis.rsm_geometry_asset import (
    capture_rsm_calibration_geometry, lower_rsm_effective_geometry,
)
from xrd_tools.analysis.stitch_operation import (
    StitchGeometryInput, StitchGeometryKind, StitchOperationPlan, StitchOperationRefused,
    capture_stitch_geometry, prepare_stitch_operation,
)
from xrd_tools.analysis.xu_stitch_calibration import (
    XuStitchCalibrationInput, canonical_surface_resource_bytes, capture_xu_stitch_calibration,
)
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.core.geometry.camera import DetectorCamera, stitch_camera
from xrd_tools.integrate.calibration_seed import calibration_seed_inputs, rough_arm_record
from xrd_tools.integrate.stitch_calibration import (
    CalibrationFit, fit_calibration, pair_validation_angles, paired_xu_calibration,
    save_calibration_pair, xu_calibration_path, xu_partner_path,
)
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, AnalysisArtifactOverwrite
from xrd_tools.session.instrument import InstrumentGeometry


MOTORS = (("del_angle", "del"), ("nu_angle", "nu"))
INSTRUMENT = InstrumentGeometry().to_record()
QUARTER = ImageOrientation(rotation=90)
PAIR_ANGLES = ((0., 0.), (5., 1.), (10., 2.))


def _provenance(path):
    return path.with_suffix(path.suffix + ".provenance.json")


def _json(path):
    return json.loads(path.read_bytes())


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def _capture(path, orientation=QUARTER):
    return capture_stitch_geometry(StitchGeometryInput(
        path, StitchGeometryKind.PYFAI_GONIOMETER_JSON, source_motors=MOTORS,
        image_rotation=orientation.rotation, image_flip=orientation.flip_horizontal,
    ))


def _pair_pins(primary):
    partner = paired_xu_calibration(primary)
    provenance = _json(_provenance(partner))
    assert provenance["pyfai_calibration"] == {
        "file": primary.name, "sha256": sha256(primary.read_bytes()).hexdigest(),
    }
    assert provenance["xu_calibration"] == {
        "file": partner.name, "sha256": sha256(partner.read_bytes()).hexdigest(),
    }
    return partner


def _expected_setup(model, shape, orientation, *, raw_layout, binning=(1, 1), index_orientation=3):
    camera = stitch_camera(orientation)
    return {
        "version": 1,
        "detector": {
            "model": model, "raw_shape": list(shape), "raw_pixel_m": [.000172, .000172],
            "binning": list(binning), "pyfai_orientation": index_orientation,
        },
        "camera": {"rows": camera.rows, "columns": camera.columns},
        "instrument": INSTRUMENT, "source_motors": dict(MOTORS), "raw_layout": raw_layout,
    }


def _assert_setup(actual, expected):
    assert isinstance(actual, dict)
    assert {key: actual.get(key) for key in expected} == expected
    assert all(key in actual for key in expected)


def _write_guided_tiff_calibration(tmp_path):
    model, _config, turned, staged_shape, _controls, frames = _turned_guided(tmp_path)
    fit = fit_calibration(frames, arm_model="stacked", turned_from=turned, instrument_geometry=INSTRUMENT)
    path = tmp_path / "guided.json"
    saved = save_calibration_pair(fit, path, validation_angles=pair_validation_angles(fit, grid=2))
    return path, saved, fit, model, staged_shape


def test_r1b_guided_tiff_fit_saves_setup_and_pair(tmp_path):
    path, saved, fit, model, staged_shape = _write_guided_tiff_calibration(tmp_path)
    setup = _json(path).get("xdart_setup")
    print("guided Fit", "TIFF", "RMS < .002", fit.rms_q < .002, "staged frame", staged_shape)
    print("guided save", path.is_file(), "partner", bool(saved.xu_path), "setup", setup)
    partner = _pair_pins(path)
    capture_xu_stitch_calibration(XuStitchCalibrationInput(partner), project_root=tmp_path)
    print("guided strict pin and XU capture", "accepted")
    assert fit.rms_q < .002
    _assert_setup(setup, _expected_setup(model, staged_shape[::-1], ImageOrientation(rotation=270), raw_layout=None))


def _write_automatic_raw_calibration(tmp_path):
    from xrd_tools.integrate.stitch_autocalibration import refine_arm_from_scan

    orientation = ImageOrientation(rotation=270, flip_horizontal=True)
    model, _config, old_turned, staged_shape, _controls, frames = _turned_guided(tmp_path)
    turned = dict(old_turned, image_flip=True)
    mirrored = tuple(replace(frame, flip=True) for frame in frames)
    seed = fit_calibration(mirrored, arm_model="stacked", turned_from=turned,
                           instrument_geometry=INSTRUMENT).asset["calibration"]
    spec = _turned_ring_scan(tmp_path / "scan", orientation=orientation)
    for image in (tmp_path / "scan" / "images").glob("*.raw"):
        points = np.fromfile(image, dtype="<i4")
        image.write_bytes(b"calibration-raw\0" + points.astype(">i4").tobytes())
    layout = {"dtype": ">i4", "header_bytes": 16}
    read = dict(detector_shape=staged_shape[::-1], raw_dtype=layout["dtype"],
                raw_header_skip=layout["header_bytes"])
    spec = replace(spec, options=dict(spec.options, read_image_kwargs=read))
    fit = refine_arm_from_scan(spec, seed, image_rotation=270, image_flip=True, max_frames=12,
                               instrument_geometry=INSTRUMENT)
    path = tmp_path / "refined.json"
    saved = save_calibration_pair(fit, path, validation_angles=pair_validation_angles(fit, grid=2))
    return path, saved, fit, model, staged_shape, orientation, layout


def test_r1b_automatic_refine_saves_its_actual_raw_layout_and_mirror(tmp_path):
    path, saved, fit, model, staged_shape, orientation, layout = _write_automatic_raw_calibration(tmp_path)
    setup = _json(path).get("xdart_setup")
    print("automatic Refine", "RMS < .005", fit.rms_q < .005, "recorded source",
          _json(_provenance(path))["automatic_refinement"]["source"]["options"]["read_image_kwargs"])
    print("refined save", path.is_file(), "partner", bool(saved.xu_path), "setup", setup)
    partner = _pair_pins(path)
    capture_xu_stitch_calibration(XuStitchCalibrationInput(partner), project_root=tmp_path)
    print("refined strict pin and XU capture", "accepted")
    assert fit.rms_q < .005
    _assert_setup(setup, _expected_setup(model, staged_shape[::-1], orientation, raw_layout=layout))


def _copy_paired_calibration(source, target):
    source_partner, target_partner = xu_partner_path(source), xu_partner_path(target)
    copy2(source, target)
    copy2(_provenance(source), _provenance(target))
    copy2(source_partner, target_partner)
    copy2(_provenance(source_partner), _provenance(target_partner))


def _repin(primary):
    partner = xu_partner_path(primary)
    pins = _json(_provenance(partner))
    pins.update(
        pyfai_calibration={"file": primary.name, "sha256": sha256(primary.read_bytes()).hexdigest()},
        xu_calibration={"file": partner.name, "sha256": sha256(partner.read_bytes()).hexdigest()},
    )
    _write_json(_provenance(partner), pins)


@pytest.fixture
def compatibility_pair(tmp_path):
    baseline, extended = (tmp_path / name for name in ("plain.json", "extended.json"))
    candidate = os.environ.get("XDART_SETUP_RELEASED_PAIR")
    if candidate:
        # The rough-dialog writer emits the original pair. Verify it as written before making a
        # companion fixture that differs only in the setup block and the file pins.
        source = Path(candidate)
        _pair_pins(source)
        extended = tmp_path / source.name
        assert baseline != extended
        _copy_paired_calibration(source, extended)
        _pair_pins(extended)
        extended_record = _json(extended)
        assert extended_record["xdart_setup"]["version"] == 1
        print("reading actual candidate-emitted primary and partner bytes", source.name)
    else:
        original_record = _rough("Pilatus100k", QUARTER)
        fit = CalibrationFit("multigeometry", {
            "calibration": original_record,
            "provenance": {
                "calibration_kind": "direct_beam_not_ring_fitted", "frames": [],
                "source_motors": dict(MOTORS), "image_rotation": 90, "instrument_geometry": INSTRUMENT,
            },
        }, 0., 0., 0, "Direct beam")
        save_calibration_pair(fit, extended, validation_angles=PAIR_ANGLES)
        _pair_pins(extended)
        extension = _expected_setup("Pilatus100k", (195, 487), QUARTER,
                                    raw_layout={"dtype": "<i4", "header_bytes": 0})
        extended_record = dict(original_record, xdart_setup=extension)
        _write_json(extended, extended_record)
        _repin(extended)

    _copy_paired_calibration(extended, baseline)
    _write_json(baseline, {key: value for key, value in extended_record.items() if key != "xdart_setup"})
    _repin(baseline)
    return baseline, extended


def test_r5a_released_geometry_consumers_accept_an_additive_pair(tmp_path, compatibility_pair):
    source = _source_receipt(tmp_path)
    outputs = tmp_path / "output"
    outputs.mkdir()
    geometry_signatures = []
    for path in compatibility_pair:
        pyfai = Goniometer.sload(str(path))
        seed = calibration_seed_inputs(path, fallback_instrument=InstrumentGeometry())
        native = _capture(path)
        plan = StitchOperationPlan(native, mode="1d", npt_1d=96, radial_range=(.1, 6.),
                                   monitor_selector=MetadataColumnSelector("I0"))
        request = prepare_stitch_operation(
            source, ModuleOutputRequest(outputs / (path.stem + ".nexus"), AnalysisArtifactKind.STITCH_1D,
                                        AnalysisArtifactOverwrite.CREATE_NEW),
            plan, project_root=tmp_path,
        )
        partner = _pair_pins(path)
        xu = capture_xu_stitch_calibration(XuStitchCalibrationInput(partner), project_root=tmp_path)
        rsm = lower_rsm_effective_geometry(capture_rsm_calibration_geometry(path.name, project_root=tmp_path))
        header = rsm.detector_header
        geometry_signatures.append((
            pyfai.wavelength, tuple(pyfai.param), tuple(pyfai.detector.shape),
            seed["beam_px"], seed["distance_m"], seed["camera"], xu.semantic_fingerprint,
            (header.Nch1, header.Nch2, header.cch1, header.cch2, header.distance),
        ))
        print(path.stem, "pyFAI", tuple(pyfai.detector.shape), "seed", seed["camera"].to_xu(),
              "native capture and preparation", type(request).__name__,
              "strict XU pair", "accepted", "RSM lowered", (header.Nch1, header.Nch2))
    print("legacy and extension geometry signatures equal", geometry_signatures[0] == geometry_signatures[1])
    assert geometry_signatures[0] == geometry_signatures[1]
    assert geometry_signatures[0][2] == (487, 195)
    assert geometry_signatures[0][-1][:2] == (195, 487)


@pytest.mark.parametrize("side", ["primary", "partner"])
def test_r5a_strict_xu_consumer_refuses_modified_bytes(tmp_path, compatibility_pair, side):
    _baseline, extended = compatibility_pair
    partner = _pair_pins(extended)
    assert xu_calibration_path(extended, tmp_path) == partner
    path = extended if side == "primary" else partner
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError) as refused:
        xu_calibration_path(extended, tmp_path)
    print("pair refused modified", side, str(refused.value))
    expected = "was not made from" if side == "primary" else "is not the xrayutilities file saved with"
    assert expected in str(refused.value)


@pytest.mark.parametrize("problem", ["future-version", "contradictory-camera"])
def test_r5b_setup_aware_capture_refuses_a_bounded_bad_extension(compatibility_pair, problem):
    _baseline, path = compatibility_pair
    record = _json(path)
    if problem == "future-version":
        record["xdart_setup"]["version"] = 999
    else:
        record["xdart_setup"]["camera"] = {"rows": "x-", "columns": "z+"}
    _write_json(path, record)
    pyfai = Goniometer.sload(str(path))
    print(problem, "pyFAI still loads original detector", tuple(pyfai.detector.shape))
    refusal = None
    try:
        _capture(path)
    except StitchOperationRefused as error:
        refusal = error
    print(problem, "native capture", "accepted" if refusal is None else f"{refusal.code}: {refusal}")
    assert tuple(pyfai.detector.shape) == (487, 195)
    assert refusal is not None, f"native capture ignored {problem} in xdart_setup"
    expected = "version" if problem == "future-version" else "camera"
    assert expected in str(refusal).lower()


def _write_binned_calibration(tmp_path):
    orientation = ImageOrientation(rotation=180)
    record = rough_arm_record(distance_m=.6, detector="Pilatus100k", beam_px=(81., 45.),
                              wavelength_m=1e-10, orientation=2, camera=orientation)
    record["detector_config"]["binning"] = [2, 2]
    fit = CalibrationFit("multigeometry", {
        "calibration": record,
        "provenance": {
            "calibration_kind": "direct_beam_not_ring_fitted", "frames": [],
            "source_motors": dict(MOTORS), "image_rotation": 180, "instrument_geometry": INSTRUMENT,
        },
    }, 0., 0., 0, "Direct beam")
    path = tmp_path / "binned.json"
    saved = save_calibration_pair(fit, path, validation_angles=PAIR_ANGLES)
    return path, saved, orientation


def test_r1b_binned_index_orientation_preserves_actual_calibrated_geometry(tmp_path):
    path, saved, orientation = _write_binned_calibration(tmp_path)
    setup = _json(path).get("xdart_setup")
    detector = Goniometer.sload(str(path)).detector
    print("binned native file", tuple(detector.shape), detector.binning, int(detector.orientation),
          "partner refusal", repr(saved.xu_refusal), "setup", setup)
    assert tuple(detector.shape) == (97, 243)
    assert tuple(detector.binning) == (2, 2) and int(detector.orientation) == 2
    assert saved.xu_path is None and "orientation" in saved.xu_refusal
    _capture(path, orientation)
    print("binned native capture", "accepted")
    expected = _expected_setup("Pilatus100k", (97, 243), orientation, raw_layout=None,
                               binning=(2, 2), index_orientation=2)
    expected["detector"]["raw_pixel_m"] = [.000344, .000344]
    _assert_setup(setup, expected)


def _copied_preframe_data(tmp_path):
    configured = os.environ.get("XDART_TEST_DATA")
    pairs = Path(configured or "") / "stitching" / "GIXRD_Fatigue_Radha"
    scan14 = Path(configured or "") / "stitching" / "data" / "calibration" / "MG_gonio_object_5images.json"
    if not configured or not (pairs / "LaB6_11p27keV_dist_p33m_scan7.json").is_file() or not scan14.is_file():
        pytest.skip("needs XDART_TEST_DATA with stitching/GIXRD_Fatigue_Radha and stitching/data/calibration")
    for suffix in ("", "_2"):
        stem = "LaB6_11p27keV_dist_p33m_scan7" + suffix
        for extension in (".json", ".json.provenance.json", ".xu.json", ".xu.json.provenance.json"):
            copy2(pairs / (stem + extension), tmp_path / (stem + extension))
    copy2(scan14, tmp_path / scan14.name)
    # Scan 14's canonical xrayutilities example ships with xrd_tools.
    (tmp_path / "canonical_surface.xu.json").write_bytes(canonical_surface_resource_bytes())


def test_r4a_released_preframe_native_pixels_and_independent_partner(tmp_path):
    from pyFAI.units import get_unit_fiber
    from xrd_tools.analysis.stitch_operation import _runtime_geometry
    from xrd_tools.integrate.gid import _fiber_from_integrator
    from xrd_tools.integrate.multi import create_multigeometry_integrators_from_geometry
    from xrd_tools.integrate.stitch_gi import StitchGI

    _copied_preframe_data(tmp_path)
    stem = "LaB6_11p27keV_dist_p33m_scan7"
    old, current = (tmp_path / (stem + suffix + ".json") for suffix in ("", "_2"))
    partners = [_pair_pins(path) for path in (old, current)]
    xu_cameras = [tuple(_json(path)["xrayutilities"]["camera"]) for path in partners]
    rsm_cameras = [lower_rsm_effective_geometry(
        capture_rsm_calibration_geometry(path.name, project_root=tmp_path)
    ).diffractometer_projection.camera for path in (old, current)]
    print("XU partner frames", xu_cameras, "RSM raw cameras", rsm_cameras)
    gi = StitchGI(("q_ip", "q_oop"), incidence_motor="eta", tilt_motor="chi", sample_orientation=2,
                  sample_motors=(("mu", "mu"), ("phi", "phi")))
    normal = gi.normal({"eta": .145, "chi": 90., "mu": 0., "phi": -3.7197656})
    incidence, tilt = gi.pyfai_angles(normal)
    pixel_facts = []
    for path, turn in ((old, 0), (old, 180), (current, 180)):
        geometry = _capture(path, ImageOrientation(rotation=turn))
        diff, orientation = _runtime_geometry(geometry, geometry.content)
        ai, = create_multigeometry_integrators_from_geometry(diff, {
            "del": np.array([30.]), "nu": np.array([0.]),
        })
        shape = tuple(ai.detector.shape)
        corner = np.zeros(shape, dtype=np.uint8)
        corner[0, 0] = 1
        pixel = next(zip(*np.nonzero(orientation.apply(corner))))
        fiber = _fiber_from_integrator(ai, incident_angle=incidence, tilt_angle=tilt, sample_orientation=2)
        unit = get_unit_fiber("qoop_A^-1", incident_angle=math.radians(incidence), tilt_angle=math.radians(tilt),
                              sample_orientation=2)
        q_oop = float(fiber.array_from_unit(shape, "center", unit, scale=True)[pixel])
        chi = float(ai.chi(np.array([pixel[0]], dtype=float), np.array([pixel[1]], dtype=float))[0])
        facts = (orientation.rotation, tuple(map(int, pixel)), round(q_oop, 6), round(chi, 6))
        pixel_facts.append(facts)
        print("native", path.stem, "turn, transformed raw corner, q_oop, chi", facts)
    independent = tmp_path / "canonical_surface.xu.json"
    source = tmp_path / "MG_gonio_object_5images.json"
    direct = capture_xu_stitch_calibration(XuStitchCalibrationInput(independent), project_root=tmp_path)
    with pytest.raises(ValueError, match="no xrayutilities partner"):
        paired_xu_calibration(source)
    print("scan14 independent XU capture", bool(direct), "native pairing refused")
    assert xu_cameras == [("x-", "z+"), ("x+", "z-")]
    assert rsm_cameras == [("x-", "z+"), ("x-", "z+")]
    assert [fact[:2] for fact in pixel_facts] == [
        (0, (0, 0)), (180, (511, 1027)), (180, (511, 1027)),
    ]
    np.testing.assert_allclose(
        [fact[2:] for fact in pixel_facts],
        [(-3.118585, -1.772648), (-2.545730, -1.318332), (3.120022, 1.365966)],
        rtol=0, atol=2e-6,
    )


@pytest.mark.parametrize(
    "make,model,shape,pitch,index,camera,raw_layout",
    [
        (_write_guided_tiff_calibration, "Pilatus300kw", (195, 1475), .000172, 3,
         DetectorCamera("z+", "x+"), None),
        (_write_automatic_raw_calibration, "Pilatus300kw", (195, 1475), .000172, 3,
         DetectorCamera("z-", "x+"), (">i4", 16)),
        (_write_binned_calibration, "Pilatus100k", (97, 243), .000344, 2,
         DetectorCamera("x-", "z+"), None),
    ],
    ids=["guided-tiff", "automatic-raw-with-mirror", "binned-rough-native-only"],
)
def test_r1b_read_actual_emitted_records_and_adopt_saved_bytes(
    tmp_path, make, model, shape, pitch, index, camera, raw_layout,
):
    from xrd_tools.core.geometry.stacked_arm import StackedDetectorArm
    from xrd_tools.integrate.calibration_setup import RawLayout, read_calibration_setup

    path, *_ = make(tmp_path)
    setup = read_calibration_setup(path.name, tmp_path)
    expected_layout = RawLayout(*raw_layout) if raw_layout else None
    print("saved fit read", path.name, setup.detector, setup.camera, setup.raw_layout, dict(setup.origins))
    expected_partner = _pair_pins(path) if index == 3 else None
    assert setup.path == path and setup.primary_sha256 == sha256(path.read_bytes()).hexdigest()
    assert setup.partner_path == expected_partner
    assert setup.detector.model == model and setup.detector.raw_shape == shape
    assert setup.detector.raw_pixel_m == (pitch, pitch) and setup.detector.pyfai_orientation == index
    assert setup.camera == camera and setup.raw_layout == expected_layout
    assert setup.record["xdart_setup"]["instrument"] == INSTRUMENT
    assert replace(setup.instrument, zeros=()) == InstrumentGeometry() and setup.source_motors == MOTORS
    arm = StackedDetectorArm.from_pyfai_goniometer(setup.record, dict(MOTORS))
    assert setup.instrument.arm_zeros() == arm.motor_zeros()
    assert {setup.origins[key] for key in ("camera", "detector", "instrument", "source_motors")} == {"authored"}
    assert setup.origins["raw_layout"] == ("authored" if raw_layout else "authored_unset")
    assert setup.mask is None and not setup.warning and not setup.preframe


def test_r1b_read_sparse_record_keeps_unknown_fields_local(tmp_path):
    from xrd_tools.integrate.calibration_setup import read_calibration_setup

    path = tmp_path / "sparse.json"
    record = _rough("Pilatus100k", ImageOrientation())
    _write_json(path, dict(record, xdart_setup={"version": 1, "raw_layout": None}))
    setup = read_calibration_setup(path.name, tmp_path)
    print("sparse fitted facts", setup.detector, dict(setup.origins), setup.warning)
    assert setup.camera is setup.native_orientation is setup.instrument is setup.raw_layout is setup.mask is None
    assert setup.source_motors == () and not setup.preframe and setup.partner_path is None
    assert setup.detector.model == "Pilatus100k" and setup.detector.raw_shape == (195, 487)
    assert setup.detector.raw_pixel_m == (.000172, .000172)
    assert setup.origins == {
        "camera": "local", "detector": "fit", "instrument": "local", "source_motors": "local",
        "raw_layout": "authored_unset", "mask": "local",
    }
    assert "unverified" in setup.warning
    assert setup.record["param"] == record["param"]
