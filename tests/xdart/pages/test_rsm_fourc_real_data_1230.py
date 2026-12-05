"""RSM-FOURC-1230 rows D0–D8 on his own data (Sr2IrO4_S6), frozen before the writer.

His picks (2026-12-04): fourc as RSM's own preset; one calibration per setup typed in Calibrate's 2 · Rough geometry
and saved there; the ROI is a Mask File written with the mask window's Keep only; parity on scans 67 and 4, exact,
through a real Run; science by Monitor with i0. His folder is read in place and never written (D7); outputs go under
pytest's tmp. His notebook's pickles (RSM-3D_FourC_Eiger1M_April.ipynb) are the parity reference, loaded only from
his folder.

Parity setup (HANDOFF-RSM-FOURC-1230.md, "Frozen acceptance oracle"): Normalize None, Threshold Low 0 / High 1e6,
every other correction off, bins (200, 200, 200), L typed to the pickle's bin centres z[k0]..z[k0+199] around its
peak (the voxel cap is 8,000,000), compared on the interior L planes 1-198 (a typed range's end planes are half
fed). His notebook also blanks every pixel that is constant over the scan (his zero-spread rule; xdart keeps them):
scan 4 has none, so its Mask File is the rectangle alone and H and K are Auto; on 67 the rule is passed as a Mask
File (the rectangle plus his constant pixels) with H and K typed to his axes, measured bit for bit on da0efc715
(probe/area_parity.txt: 0 voxels differ on 67, 0 on 4 at the exact extent).
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
from pyqtgraph.Qt import QtWidgets

from tests.core.test_rsm_fourc_1230 import C3_HOLDS
from tests.xdart.pages.test_rsm_page import _close, _page, _wait
from tests.xdart.scattering.test_lt_data_format import _choose
from xdart.gui.tabs.scattering.controls_inventory import THRESHOLD_MAX, THRESHOLD_MIN
from xdart.gui.tools import normalization_values as normalization
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.rsm_geometry_asset import (
    capture_rsm_calibration_geometry, lower_rsm_effective_geometry, rsm_effective_pixel_q_map,
)
from xrd_tools.analysis.rsm_operation import RSMNormalizationPolicy, run_rsm_operation_v2
from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
from xrd_tools.core.geometry.camera import DetectorCamera, mounting_description
from xrd_tools.integrate.calibration_setup import read_calibration_setup
from xrd_tools.io.image import load_mask
from xrd_tools.io.spec import get_energy_and_UB, read_spec_scan_columns

_DATA = os.environ.get("XDART_TEST_DATA")
_SPEC_PATTERN = "*/Sr2IrO4_S6/Sr2IrO4_S6"
_SPEC_FILES = tuple(candidate for candidate in Path(_DATA).glob(_SPEC_PATTERN) if candidate.is_file()) if _DATA else ()
SPEC = _SPEC_FILES[0] if len(_SPEC_FILES) == 1 else None
IMAGES = SPEC.parent if SPEC is not None else None
DATA_ROOT = IMAGES.parent if IMAGES is not None else None
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(SPEC is None, reason=f"XDART_TEST_DATA must contain exactly one SPEC file matching {_SPEC_PATTERN}"),
]
SHAPE = (1065, 1030)  # his Eiger 1M, stored
# Calibrate uses the physical horizontal camera. The notebook used the rotated SPEC model's camera.
SETUPS = {
    67: {"name": "sr2iro4_analyzer", "camera": ("x+", "z+"), "notebook_camera": ("z-", "x+"),
         "mounting": "180° CW, horizontal flip", "distance": "1000", "beam": (514, 530),
         "keep": "570, 750, 50, -50", "rect": (570, 750, 50, 980)},
    4: {"name": "sr2iro4_no_analyzer", "camera": ("x-", "z-"), "notebook_camera": ("z+", "x-"),
        "mounting": "upright, horizontal flip", "distance": "402.9", "beam": (515, 534),
        "keep": "300, 500, 50, -50", "rect": (300, 500, 50, 980)},
}
ENERGY_KEV = "11.21501"  # 12.398419843320026 / #G1's 1.105520564 Å
FOURC_HOLDS = ['non-psic-custom-two-circle-and-sixc-geometry-assets'
               if hold == 'non-psic-custom-fourc-two-circle-and-sixc-geometry-assets' else hold for hold in C3_HOLDS]


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _snapshot(root: Path):
    return sorted((str(path.relative_to(root)), path.stat().st_size, path.stat().st_mtime_ns)
                  for path in root.rglob("*") if path.is_file())


def _outside(rect):
    mask = np.ones(SHAPE, dtype=bool)
    mask[rect[0]:rect[1], rect[2]:rect[3]] = False
    return mask


def _on_scan(page, qapp, project: Path, scan: int):
    _choose(qapp, page._rows["data_format"], "spec_container")
    page.set_field("project_root", str(project))
    page.set_sources([str(SPEC)])
    page.set_field("scan", str(scan))
    page.set_field("image_dir", str(IMAGES))
    page.set_field("normalization", normalization.NONE)
    page.set_field("offset", "0")
    for key, off in (("static_hot", ""), ("hot_pixels", "Off"), ("dead_pixels", "Off")):  # before and after hot pixels
        if key in page._rows:
            page.set_field(key, off)
    page._threshold_edited(THRESHOLD_MIN, 0.0)
    page._threshold_edited(THRESHOLD_MAX, 1e6)
    page.resolve_source()
    _wait(page, qapp, lambda: not page.active(), seconds=120)


def _rough_calibration(page, qapp, project: Path, setup) -> Path:
    """2 · Rough geometry in the calibration window opened from the page: fourc, his camera, Eiger1M, distance,
    beam pixel and energy, then Save as calibration… (row C's pattern), adopted on the Calibration row."""
    page._calibrate()
    dialog = page._calibration_dialog
    _wait(page, qapp, lambda: not dialog.active(), seconds=120)
    editor = dialog.geometry_editor
    editor.geometry.setCurrentIndex(editor.geometry.findData("fourc"))
    qapp.processEvents()
    editor.plane.setCurrentIndex(editor.plane.findData("horizontal"))
    camera = DetectorCamera(*setup["camera"])
    dialog.camera.set_value(camera)
    beam = camera.image_orientation().apply_pixel((515, 530), SHAPE)
    assert beam == setup["beam"]
    dialog.rough_mode.setCurrentIndex(dialog.rough_mode.findData("manual"))
    for key, value in (("beam_detector", "Eiger1M"), ("rough_distance", setup["distance"]),
                       ("beam_pixel", f"{beam[0]:g}, {beam[1]:g}"), ("rough_energy", ENERGY_KEV)):
        dialog._set_field_text(key, value)
    target = (project / "calibration" / f"{setup['name']}.json").resolve()
    target.parent.mkdir(exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
        dialog.save_rough_button.click()
        deadline = time.monotonic() + 120
        while (dialog.active() or page._value("geometry_path") != str(target)) and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
    assert page._value("geometry_path") == str(target), dialog.status.text()
    saved = read_calibration_setup(target, project, purpose="xu")
    assert saved.camera == camera and mounting_description(saved.camera) == setup["mounting"]
    assert saved.instrument.plane == "horizontal"
    assert saved.xu_receipt.projection.value["acquisition"]["source_motors"] == {"del": None, "nu": "tth"}
    dialog.close()
    return target


def _keep_only_mask(page, qapp, project: Path, setup):
    """The page's Make Mask window: Keep only as he types his roi, then Save mask; it fills Mask File. The parent's
    window has no Keep only (row D0 fails on that); there the rectangle is written with numpy so that the other rows
    reach their own checks."""
    page._make_mask()
    dialog = page._authoring_dialogs[-1]
    keep_only = getattr(dialog, "keep_only", None)
    if keep_only is None:
        path = project / f"{setup['name']}-rect-mask.npy"
        np.save(path, _outside(setup["rect"]).astype(np.uint8))
        page.set_field("mask_path", str(path))
        dialog.close()
        return path, False
    saved = []
    dialog.maskSaved.connect(saved.append)  # the second setup's Mask File may already hold the first's mask
    keep_only.setText(setup["keep"])
    dialog.save_mask.click()

    def adopted():
        return bool(saved) and Path(str(page._value("mask_path"))).resolve() == Path(saved[0]).resolve()
    deadline = time.monotonic() + 120
    while not adopted() and time.monotonic() < deadline:
        qapp.processEvents()
        page._poll()
        time.sleep(0.01)
    assert adopted() and saved[0].endswith("-mask.edf"), (saved, page._value("mask_path"), dialog.status.text())
    dialog.close()
    return Path(saved[0]), True


@pytest.fixture(scope="module")
def real_data(qapp, tmp_path_factory):
    before = _snapshot(DATA_ROOT)
    project = tmp_path_factory.mktemp("real-data-project")
    # Finite RSM requires sources, assets and outputs under Project. The smallest shared tree lets us
    # read the Drive-synced source in place while retaining all mutable assets and outputs in pytest's tmp.
    run_project = Path(os.path.commonpath((project.resolve(), DATA_ROOT.resolve())))
    output_folder = project / "maps"
    output_folder.mkdir()
    page = _page(qapp)
    built = {"project": project, "run_project": run_project, "before": before, "page": page, "setups": {}}
    try:
        for scan, setup in SETUPS.items():
            _on_scan(page, qapp, project, scan)
            calibration = _rough_calibration(page, qapp, project, setup)
            mask, from_window = _keep_only_mask(page, qapp, project, setup)
            built["setups"][scan] = {"calibration": calibration, "mask": mask, "from_window": from_window}
        for scan, saved in built["setups"].items():
            page.set_field("output_path", str(output_folder))
            _on_scan(page, qapp, run_project, scan)
            page.set_field("geometry_path", str(saved["calibration"]))
            page.set_field("mask_path", str(saved["mask"]))
            page.resolve_source()
            _wait(page, qapp, lambda: not page.active(), seconds=120)
            saved["form"] = page.build_form()
        yield built
    finally:
        _close(page, qapp)


def _pickle(scan: int):
    import pickle
    # His own notebook's pickle, the kickoff's named parity reference: loaded only from his folder, read-only.
    with open(DATA_ROOT / "processed_data" / f"Sr2IrO4_S6_{scan}.pkl", "rb") as handle:
        x, y, z, ref = pickle.load(handle)
    k0 = int(np.unravel_index(np.argmax(ref), ref.shape)[2]) - 100
    assert 0 < k0 and k0 + 200 < ref.shape[2]
    return np.asarray(x), np.asarray(y), np.asarray(z), np.asarray(ref), k0


def _parity_form(form, output: Path, grid_range, mask_path=None):
    """The page's form with every correction off but the Mask File and Int's Threshold, at 200³."""
    corrections = replace(form.corrections, solid_angle=False, polarization_factor=None,
                          **({} if mask_path is None else {"mask_path": str(mask_path)}))
    changes = {} if mask_path is None else {"expected_mask_sha256": None}
    return replace(form, output_path=output, output_family=None, corrections=corrections, bins=(200, 200, 200),
                   grid_range=grid_range, **changes)


def _page_parity_run(real_data, qapp, scan, name, grid_range, *, mask_path=None):
    page, project = real_data["page"], real_data["project"]
    setup = real_data["setups"][scan]
    _on_scan(page, qapp, real_data["run_project"], scan)
    page.set_field("geometry_path", str(setup["calibration"]))
    page.set_field("mask_path", str(setup["mask"] if mask_path is None else mask_path))
    output_folder = project / name
    output_folder.mkdir()
    page.set_field("output_path", str(output_folder))
    page.set_field("solid_angle", "Off")
    page.set_field("polarization", "")
    page.set_field("grid", "Full 200×200×200")
    for axis, limits in zip("hkl", grid_range, strict=True):
        page.set_field(f"{axis}_range_auto", limits is None)
        if limits is not None:
            page.set_field(f"{axis}_range_low", limits[0])
            page.set_field(f"{axis}_range_high", limits[1])

    page.begin_preview()
    _wait(page, qapp, lambda: not page.active(), seconds=300)
    readiness = page.run_bar.readinessLabel.full_text()
    assert readiness.startswith("Preview ready"), readiness  # parent refuses the fourc calibration
    page.preview_dialog.hide()
    form = page.build_form()
    assert form.grid_range == grid_range and form.bins == (200, 200, 200)
    output = str(form.output_path)
    page.begin_run()
    _wait(page, qapp, lambda: not page.active(), seconds=600)
    assert page.run_bar.readinessLabel.full_text() == f"Saved {Path(output).name}"
    committed = page._results[output]
    assert page.reopen(output)
    _wait(page, qapp, lambda: not page.active())
    reopened = page._results[output]
    assert reopened is not committed and reopened.result_fingerprint == committed.result_fingerprint
    return reopened


def _assert_saved_axes(result, x, y, z):
    # The artifact stores float32 axes. Round the independent notebook reference to that format.
    axes = dict(result.axes)
    for name, expected in zip(("h", "k", "l"), (x, y, z), strict=True):
        assert axes[name].dtype == np.float32
        np.testing.assert_array_equal(axes[name], expected.astype(np.float32))


def _assert_voxel_parity(result, x, y, z, ref, k0, *, finite_voxels):
    _assert_saved_axes(result, x, y, z[k0:k0 + 200])
    mine = np.asarray(result.intensity)[:, :, 1:199]
    assert mine.dtype == np.float32
    theirs = ref[:, :, k0 + 1:k0 + 199].astype(np.float32)
    empty = np.isnan(mine)
    assert np.all(theirs[empty] == 0), "an empty voxel must be his 0"
    assert np.count_nonzero(np.isfinite(mine)) == finite_voxels
    np.testing.assert_array_equal(mine[~empty], theirs[~empty])
    assert np.unravel_index(np.nanargmax(mine), mine.shape) == np.unravel_index(np.argmax(theirs), theirs.shape)


def _constant_pixels(scan: int, rect) -> np.ndarray:
    """His zero-spread rule's pixels, as his notebook finds them: over the scan's frames, above 1e6 blanked first."""
    import h5py
    import hdf5plugin  # noqa: F401 (the Eiger's bitshuffle filter)
    with h5py.File(IMAGES / f"Sr2IrO4_S6_scan{scan:03d}_master.h5", "r") as handle:
        frames = handle["entry/data/data_000001"][:, rect[0]:rect[1], rect[2]:rect[3]].astype(float)
    frames[frames > 1e6] = np.nan
    constant = np.zeros(SHAPE, dtype=bool)
    constant[rect[0]:rect[1], rect[2]:rect[3]] = np.std(frames, axis=0) == 0
    return constant


def test_d0_the_masks_come_from_the_mask_windows_keep_only(real_data):
    for scan, setup in SETUPS.items():
        assert real_data["setups"][scan]["from_window"], scan  # parent: the window has no Keep only
        np.testing.assert_array_equal(load_mask(str(real_data["setups"][scan]["mask"])), _outside(setup["rect"]))


def test_d1_scan_67_matches_his_pickle_voxel_for_voxel(real_data, qapp):
    scan = 67
    x, y, z, ref, k0 = _pickle(scan)
    rule = real_data["project"] / "d1-his-rule-mask.npy"
    np.save(rule, (_outside(SETUPS[scan]["rect"]) | _constant_pixels(scan, SETUPS[scan]["rect"])).astype(np.uint8))
    result = _page_parity_run(
        real_data, qapp, scan, "d1",
        ((float(x[0]), float(x[-1])), (float(y[0]), float(y[-1])), (float(z[k0]), float(z[k0 + 199]))),
        mask_path=rule,
    )
    assert json.loads(result.provenance_json)["holds"] == FOURC_HOLDS
    assert "rows 570–749, columns 50–979" in real_data["page"].preview_text.toPlainText()
    _assert_voxel_parity(result, x, y, z, ref, k0, finite_voxels=1_054_115)


def test_d1_scan_67_as_he_runs_it_keeps_his_peak_and_lineout(real_data, qapp):
    """His science setup (the Keep only rectangle alone, H and K Auto): xdart keeps the constant pixels his rule
    blanks, so the peak voxel is his and the 7 × 7 L lineout through it is within 1e-4 (3.5e-5 measured)."""
    scan = 67
    x, y, z, ref, k0 = _pickle(scan)
    result = _page_parity_run(real_data, qapp, scan, "d1-science", (None, None, (float(z[k0]), float(z[k0 + 199]))))
    _assert_saved_axes(result, x, y, z[k0:k0 + 200])
    mine = np.asarray(result.intensity)
    i, j, k = np.unravel_index(np.argmax(ref[:, :, k0:k0 + 200]), (200, 200, 200))
    assert np.unravel_index(np.nanargmax(mine[:, :, 1:199]), (200, 200, 198)) == (i, j, k - 1)
    line = np.nansum(mine[i - 3:i + 4, j - 3:j + 4, 1:199], axis=(0, 1))
    theirs = ref[i - 3:i + 4, j - 3:j + 4, k0 + 1:k0 + 199].sum(axis=(0, 1))
    assert float(np.max(np.abs(line - theirs)) / np.max(np.abs(theirs))) <= 1e-4


def test_d2_scan_4_matches_his_pickle_voxel_for_voxel(real_data, qapp):
    scan = 4
    x, y, z, ref, k0 = _pickle(scan)
    result = _page_parity_run(real_data, qapp, scan, "d2", (None, None, (float(z[k0]), float(z[k0 + 199]))))
    assert "rows 300–499, columns 50–979" in real_data["page"].preview_text.toPlainText()
    _assert_voxel_parity(result, x, y, z, ref, k0, finite_voxels=758_096)


@pytest.mark.parametrize("scan", [67, 4])
def test_d3_each_calibration_maps_the_beam_pixel_to_specs_own_hkl(real_data, scan):
    receipt = capture_rsm_calibration_geometry(str(real_data["setups"][scan]["calibration"]), project_root=real_data["project"])
    effective = lower_rsm_effective_geometry(receipt)  # parent: the capture refuses fourc
    projection = effective.diffractometer_projection
    assert projection.sample_circles == ("z-", "y+", "z-") and projection.detector_circles == ("z-",)
    assert effective.scattering_plane == "horizontal"
    assert tuple(projection.camera) == SETUPS[scan]["notebook_camera"]
    mapper = rsm_effective_pixel_q_map(effective)
    energy, ub = get_energy_and_UB(str(SPEC), f"{scan}.1")
    columns, motors, _ = read_spec_scan_columns(str(SPEC), f"{scan}.1")
    columns, motors = dict(columns), dict(motors)
    points = len(columns["phi"])
    angles = [np.asarray(columns[name], dtype=float) if name in columns else np.full(points, float(motors[name]))
              for name in ("th", "chi", "phi", "tth")]
    q = mapper.pixel_q(angles, float(mapper.mapped_energy(energy)), UB=np.asarray(ub, dtype=float),
                       roi=(530, 532, 515, 517), image_shape=(points, 2, 2))
    for axis, name in enumerate(("H", "K", "L")):
        np.testing.assert_allclose(np.asarray(q[axis])[:, 0, 0], np.asarray(columns[name], dtype=float),
                                   rtol=0, atol=1e-5)


def test_d4_preview_names_fourc_its_ub_check_and_the_crop(real_data, qapp):
    page = real_data["page"]
    scan = 67
    page.set_field("scan", str(scan))
    page.set_field("geometry_path", str(real_data["setups"][scan]["calibration"]))
    page.set_field("mask_path", str(real_data["setups"][scan]["mask"]))
    page.resolve_source()
    _wait(page, qapp, lambda: not page.active(), seconds=120)
    page.begin_preview()
    _wait(page, qapp, lambda: not page.active(), seconds=300)
    text = page.preview_text.toPlainText()
    assert ("Diffractometer: fourc (th, chi, phi, tth), horizontal scattering plane, from the calibration's "
            "instrument record; mu and gam are not read") in text, (
                text, page.run_bar.readinessLabel.full_text())  # parent: Preview refuses fourc
    ub = re.search(r"#G3; recomputed from \(0 0 1\) and \(-1 -1 22\) in fourc's directions it agrees to "
                   r"([0-9.eE+-]+)", text)
    assert ub is not None and float(ub.group(1)) <= 1e-6, text
    assert ("Detector crop: rows 570–749, columns 50–979 of the stored image (167,400 of 1,094,856 mapped pixels), from "
            "the Mask File") in text, text
    assert page._value("adv_angle_mapping") == "th=th, chi=chi, phi=phi, tth=tth"
    tips = [widget.toolTip() for widget in (page._rows["adv_angle_mapping"],
                                            *page._rows["adv_angle_mapping"].findChildren(QtWidgets.QWidget))]
    assert any("From calibration: th, chi, phi, tth" in tip for tip in tips), tips


def test_d5_the_notebook_export_replays_the_same_map(real_data):
    from xrd_tools.notebooks.operation_replay import _restore_forms, capture_rsm_forms, run_operation_replay
    scan = 4
    x, y, z, ref, k0 = _pickle(scan)
    project = real_data["project"]
    run_project = real_data["run_project"]
    form = _parity_form(real_data["setups"][scan]["form"], project / "d5.nexus", (None, None, (float(z[k0]), float(z[k0 + 199]))))
    configuration = json.loads(json.dumps(capture_rsm_forms((form,))))
    restored, = _restore_forms("rsm", configuration, data_root=run_project, output_root=run_project)
    assert restored.fingerprint == form.fingerprint
    original = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request)  # parent: refuses fourc
    assert original.terminal.disposition is ModuleDisposition.COMMITTED, original.terminal
    replayed, = run_operation_replay("rsm", configuration, data_root=run_project, output_root=project / "replayed")
    assert replayed.terminal.disposition is ModuleDisposition.COMMITTED, replayed.terminal
    assert replayed.payload.result_fingerprint == original.payload.result_fingerprint


def test_d6_scan_29_normalized_by_i0_is_admitted(real_data, qapp):
    """Monitor i0 (4 s counts) rescales the analyzer map without changing its finite support."""
    page = real_data["page"]
    page.set_field("scan", "29")
    page.set_field("geometry_path", str(real_data["setups"][67]["calibration"]))
    page.set_field("mask_path", str(real_data["setups"][67]["mask"]))
    page.set_field("solid_angle", "Off")
    page.set_field("polarization", "")
    page.set_field("normalization", normalization.MONITOR)
    page.set_field("monitor", "i0")
    page.resolve_source()
    _wait(page, qapp, lambda: not page.active(), seconds=120)
    scaled_form = replace(page.build_form(), output_path=real_data["project"] / "d6-i0.nexus", output_family=None,
                          bins=(40, 40, 40))
    page.set_field("normalization", normalization.NONE)
    raw_form = replace(scaled_form, output_path=real_data["project"] / "d6-raw.nexus",
                       normalization=RSMNormalizationPolicy.identity())
    scaled_request = prepare_rsm_tool_v2(scaled_form).request  # parent: refuses fourc
    assert scaled_request.plan.normalization.monitor_selector.name == "i0"
    scaled = run_rsm_operation_v2(scaled_request)
    raw = run_rsm_operation_v2(prepare_rsm_tool_v2(raw_form).request)
    assert scaled.terminal.disposition is raw.terminal.disposition is ModuleDisposition.COMMITTED
    finite = np.isfinite(raw.payload.intensity)
    assert np.array_equal(np.isfinite(scaled.payload.intensity), finite)
    assert np.any(scaled.payload.intensity[finite] != raw.payload.intensity[finite])


def test_d7_his_folder_is_untouched(real_data):
    assert _snapshot(DATA_ROOT) == real_data["before"]


def test_d8_scan_4_runs_with_default_polarization_and_solid_angle(real_data, qapp):
    project, setup = real_data["project"], real_data["setups"][4]
    page = _page(qapp)
    try:
        page.set_field("output_path", str(project / "maps"))
        _on_scan(page, qapp, real_data["run_project"], 4)
        page.set_field("geometry_path", str(setup["calibration"]))
        page.set_field("mask_path", str(setup["mask"]))
        for axis in "hkl":
            page.set_field(f"grid_{axis}", 40)
        page.resolve_source()
        _wait(page, qapp, lambda: not page.active(), seconds=120)
        corrections = page.build_form().corrections
        assert corrections.solid_angle and corrections.polarization_factor == 0.99
        volumes = []
        for name in ("d8-default", "d8-uncorrected"):
            output_folder = project / name
            output_folder.mkdir()
            page.set_field("output_path", str(output_folder))
            page.begin_preview()
            _wait(page, qapp, lambda: not page.active(), seconds=300)
            readiness = page.run_bar.readinessLabel.full_text()
            assert readiness.startswith("Preview ready"), readiness  # parent refuses fourc
            page.preview_dialog.hide()
            output = Path(page.build_form().output_path)
            page.begin_run()
            _wait(page, qapp, lambda: not page.active(), seconds=600)
            assert page.run_bar.readinessLabel.full_text() == f"Saved {output.name}"
            volumes.append(page._results[str(output)].intensity)
            page.set_field("solid_angle", "Off")
            page.set_field("polarization", "")
        corrected, uncorrected = volumes
        finite = np.isfinite(uncorrected)
        np.testing.assert_array_equal(np.isfinite(corrected), finite)
        assert np.any(corrected[finite] != uncorrected[finite])
        assert _snapshot(DATA_ROOT) == real_data["before"]
    finally:
        _close(page, qapp)
