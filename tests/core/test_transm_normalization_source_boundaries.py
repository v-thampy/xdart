from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.core.test_rsm_nexus_members import _form as _nexus_form, _write_rsm_nexus
from tests.core.test_transm_normalization_1229 import (
    _MEMBERS, _choice, _fixed_transmission, _policy, _requests, _rsm_form, _rsm_request, _transm_form,
)
from xrd_tools.analysis.module_transaction import MetadataColumnSelector
from xrd_tools.analysis.rsm_geometry_asset import install_canonical_rsm_geometry_asset
from xrd_tools.analysis.rsm_operation import RSMCoordinateFrame


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_direct_stitch_composition_uses_each_specs_physical_columns(tmp_path, backend):
    from xrd_tools.analysis.plans import run_stitch
    from xrd_tools.analysis.stitch_operation import _runtime_geometry, _runtime_plan
    from xrd_tools.integrate.xu_stitch import run_xu_hist_stitch_1d
    from xrd_tools.sources import CompositeFrameSource
    from xrd_tools.sources.spec import SpecSource

    form = _choice(_transm_form(tmp_path, backend, scans="[1,3]"), "fe")
    _fixed_transmission(form.spec_path)
    sources = [SpecSource(form.spec_path, scan=scan, image_dir=form.image_dir, require_complete_images=True,
                          read_image_kwargs=dict(detector_shape=form.detector_shape, raw_dtype=form.raw_dtype))
               for scan in ("1", "3")]
    assert sources[1].metadata_for(0)["transm"] == 0.875
    assert "transm" not in {name for name, _ in sources[1].physical_metadata_columns}
    prepared, = _requests(form)
    plan = prepared.plan
    if backend == "multigeometry":
        geometry, _ = _runtime_geometry(plan.geometry, plan.geometry.content)
        runtime = _runtime_plan(plan, geometry)
        monitor = replace(runtime, monitor_key="divFE", foil_key=None, absorption_lengths=None,
                          exposure_key=None, transmission_key=None)
        expected = run_stitch(monitor, sources)
        actual = run_stitch(runtime, sources)
    else:
        group = CompositeFrameSource(sources)
        options = dict(frame_indices=tuple(group.frame_indices), npt=64, max_frame_bytes=16 * 1024 * 1024)
        expected = run_xu_hist_stitch_1d(plan.calibration, group, monitor_key="divFE", **options)
        actual = run_xu_hist_stitch_1d(
            plan.calibration, group, monitor_key=None, foil_key=plan.foil_normalization.foil_selector.name,
            absorption_lengths=plan.foil_normalization.absorption_lengths, exposure_key="Seconds",
            transmission_key="transm", **options)
    assert np.isfinite(expected.payload.intensity).any()
    np.testing.assert_array_equal(actual.payload.intensity, expected.payload.intensity)


def test_rsm_nexus_does_not_use_a_fixed_positioner_as_recorded_transmission(tmp_path):
    install_canonical_rsm_geometry_asset(project_root=tmp_path)
    source = _write_rsm_nexus(tmp_path / "member.nxs", ub=False)
    with h5py.File(source, "r+") as stream:
        positioners = stream["entry/instrument/positioners"]
        for name, values in (("Seconds", [2.0] * 5), ("foil status", [1.0] * 5)):
            stream["entry/data"].create_dataset(name, data=values)
            positioner = positioners.create_group(name)
            positioner.attrs["NX_class"] = "NXpositioner"
            positioner.create_dataset("value", data=values)
        fixed = positioners.create_group("transm")
        fixed.attrs["NX_class"] = "NXpositioner"
        fixed.create_dataset("value", data=0.25)
    form = _nexus_form(tmp_path, source.name, frame=RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU)
    coded = _rsm_request(replace(form, normalization=_policy("fe", transmission=False)))
    automatic = _rsm_request(replace(form, normalization=_policy("fe")))
    assert automatic.plan.normalization.transmission_selector is None
    assert automatic.provenance_json == coded.provenance_json


@pytest.mark.parametrize("mixed", (False, True))
def test_rsm_keeps_a_coded_members_fixed_motor_angle_mapping(tmp_path, mixed):
    coded_rows = ((1, _MEMBERS[2]),)
    rows = ((0, _MEMBERS[0]), *coded_rows) if mixed else coded_rows
    form = _rsm_form(tmp_path, rows, "fe", transmission=False)
    member = form.members[-1]
    spec = Path(member.spec_path)
    spec.write_text(spec.read_text().replace("#O0 energy  mu", "#O0 energy  transm"), encoding="utf-8", newline="\n")
    mapped = tuple((role, MetadataColumnSelector("transm") if role == "mu" else selector)
                   for role, selector in member.motor_selectors)
    form = replace(form, members=(*form.members[:-1], replace(member, motor_selectors=mapped)))
    coded = _rsm_request(form)
    automatic = _rsm_request(replace(form, normalization=_policy("fe")))
    assert automatic.preflight.members[-1].fingerprint == coded.preflight.members[-1].fingerprint
    if mixed:
        assert automatic.plan.normalization.transmission_selector is not None
        recorded = form.members[0]
        with pytest.raises(ValueError, match="normalization selectors must be disjoint from motor selectors"):
            _rsm_request(replace(form, members=(replace(recorded, motor_selectors=mapped), form.members[-1]),
                                 normalization=_policy("fe")))
    else:
        assert automatic.provenance_json == coded.provenance_json


def test_transmission_status_distinguishes_same_named_files_in_different_folders():
    from xrd_tools.corrections.normalization import transmission_phrase

    members = (("left/sample", "scan 1", True, "foil status"), ("right/sample", "scan 1", False, "foil status"))
    assert transmission_phrase(members) == (
        "Transmission from transm: left/sample scan 1; from the foil codes in foil status: right/sample scan 1")
