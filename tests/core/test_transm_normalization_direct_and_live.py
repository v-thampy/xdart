import h5py
import numpy as np
import pytest

from tests.core.test_rsm_nexus_members import _write_rsm_nexus
from tests.core.test_transm_normalization_1229 import _codes, _policy, _preview_point
from xrd_tools.analysis.module_transaction import MetadataColumnSelector


@pytest.mark.parametrize("recorded", (False, True))
def test_direct_stitch_uses_only_per_frame_nexus_transmission(tmp_path, recorded):
    from xrd_tools.analysis import StitchPlan, run_stitch
    from xrd_tools.core.containers import PONI
    from xrd_tools.sources.nexus import NexusStackSource

    path = _write_rsm_nexus(tmp_path / "member.nxs", ub=False)
    physical = [0.5, 0.125, 0.25, 0.5, 1.0]
    divisors = np.asarray(physical if recorded else [_codes(1.0)] * 5) * 2.0
    with h5py.File(path, "r+") as stream:
        positioners = stream["entry/instrument/positioners"]
        for name, values in (("Seconds", [2.0] * 5), ("foil status", [1.0] * 5), ("divisor", divisors)):
            stream["entry/data"].create_dataset(name, data=values)
            group = positioners.create_group(name)
            group.attrs["NX_class"] = "NXpositioner"
            group.create_dataset("value", data=values)
        transmission = positioners.create_group("transm")
        transmission.attrs["NX_class"] = "NXpositioner"
        transmission.create_dataset("value", data=physical if recorded else 0.875)
        if recorded:
            stream["entry/data"].create_dataset("transm", data=physical)

    source = NexusStackSource(path, entry="entry")
    poni = PONI(dist=0.2, poni1=0.01677, poni2=0.04188, rot1=0.0, rot2=0.0, rot3=0.0,
                wavelength=1.0e-10, detector="Pilatus100k")
    options = dict(base_poni=poni, mode="1d", npt_1d=64, rot1_key="del")
    expected = run_stitch(StitchPlan(**options, monitor_key="divisor"), source)
    plan = StitchPlan(**options, foil_key="foil status", exposure_key="Seconds",
                      absorption_lengths=_policy("fe").absorption_lengths, transmission_key="transm")
    actual = run_stitch(plan, source)
    assert np.isfinite(expected.payload.intensity).any()
    np.testing.assert_array_equal(actual.payload.intensity, expected.payload.intensity)


def test_rsm_live_only_reserves_transmission_as_an_angle_when_recorded(tmp_path):
    from tests.core.test_rsm_fourc_1230 import _synthetic_fourc_form
    from xrd_tools.analysis.live_preview_rsm import RSMPreviewKernel, RSMPreviewOptions
    from xrd_tools.analysis.rsm_operation import RSMFrameCorrections

    form = _synthetic_fourc_form(tmp_path, "vertical", RSMFrameCorrections())
    member, = form.members
    motors = tuple((role, MetadataColumnSelector("transm") if role == "th" else selector)
                   for role, selector in member.motor_selectors)
    options = RSMPreviewOptions(
        project_root=form.project_root, geometry_asset=form.geometry_asset, coordinate_frame=form.coordinate_frame,
        conditioning=form.conditioning, normalization=_policy("fe"), bins=form.bins,
        max_frame_bytes=form.max_frame_bytes, max_chunk_bytes=form.max_chunk_bytes, corrections=form.corrections,
        ub=form.ub, motor_selectors=motors, detector_shape=member.detector_shape, raw_dtype=member.raw_dtype)
    kernel = RSMPreviewKernel(options, difference=False)
    columns = (("chi", 7.0), ("phi", 0.0), ("tth", 30.0), ("Seconds", 2.0), ("foil status", 0.0))
    coded = _preview_point(*columns, fixed=10.0)
    assert any(angle.tolist() == [10.0] for angle in kernel.angles(coded))
    with pytest.raises(ValueError, match="normalization selectors must be disjoint from motor selectors"):
        kernel.angles(_preview_point(*columns, ("transm", 0.5)))
