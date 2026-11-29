"""GI-CORRECTIONS-1222 stage 4, L4: a corrected output's automatic grid spans every pixel it admits at every pose.

The DESIGN's frozen-grid rule: corrected automatic bounds come from admitted pixel-coordinate extents over the accepted
poses (the producer's own unit, its detector, plan and horizon exclusions, authored windows), not from padded scout bin
centres at the first and last frames. Each row counts, with pyFAI, the admitted pixels the frozen bounds hold against a
generous range at every pose of the scan; the uncorrected outputs keep their scout freeze bit for bit.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tests.core.test_gi_int_stack import CXRO_HFO2, _fiber, _image, _plan, _scan

GENEROUS = {"q": (-20.0, 20.0), "angle": (-180.0, 180.0)}


def _optical():
    from tests.core.test_gi_int_stack import _spec
    return _spec()


def _refraction():
    from tests.core.test_gi_refraction import _refraction as refraction
    return refraction(*CXRO_HFO2)


def _freeze(plan, scan, policy="scout_union"):
    from xrd_tools.reduction.core import _apply_gi_freeze_policy
    return _apply_gi_freeze_policy(plan, scan, freeze_policy=policy, fi=None, initial_incident_angle=None)


def _pose(theta):
    return dict(incident_angle=math.radians(theta), tilt_angle=0.0, sample_orientation=1)


def _units(theta, refracted):
    """The producers' units at a pose: the refracted q_oop', |q|' and chi' when refracted, the measured ones else."""
    from xrd_tools.integrate.gid import _xdart_exit_angle_units, refracted_fiber_units
    pose = _pose(theta)
    horizontal, vertical = _xdart_exit_angle_units(incident_angle=pose["incident_angle"], tilt_angle=0.0,
                                                   sample_orientation=1, degrees=True)
    units = {"qip": "qip_A^-1", "qoop": "qoop_A^-1", "qtot": "qtot_A^-1", "chi": "chigi_deg",
             "exit_h": horizontal, "exit_v": vertical}
    if refracted:
        r = refracted_fiber_units(*CXRO_HFO2)
        units.update(qoop=r.q_oop, qtot=r.q_total, chi=r.chi_gi)
    return units


def _horizon(fi, theta):
    from tests.core.test_gi_refraction import _horizon as horizon
    return horizon(fi, _pose(theta))


def _count(scan, theta, ip, oop, ip_range, oop_range, *, refracted, npt=40, engine="cython"):
    """Admitted pixels pyFAI bins inside both ranges at one pose (the horizon masked, as a corrected output's is). The
    Cython engine folds values up to one bin below a lower bound into the first bin; the Python engine keeps the range
    exactly (`evidence/stage4/histogram_lower_edge.txt`)."""
    fi = _fiber(scan, theta)
    units = _units(theta, refracted)
    result = fi.integrate2d_fiber(_image(0), npt_ip=npt, unit_ip=units[ip], ip_range=ip_range, npt_oop=npt,
                                  unit_oop=units[oop], oop_range=oop_range, mask=_horizon(fi, theta),
                                  method=("no", "histogram", engine), **_pose(theta))
    return int(np.sum(result.count))


@pytest.mark.parametrize("bins", [10, 40, 2000])
def test_l4_a_refracted_q_oop_grid_holds_every_admitted_pixel_at_any_bin_count(bins):
    """F: a refracted q_oop profile's automatic range holds every admitted pixel at its pose: padded scout centres
    clip the outer half-bins of a coarse grid, the admitted extent clips nothing at 10, 40 or 2000 bins."""
    scan = _scan((0.25,))
    plan = replace(_plan("q_oop", "qip_qoop", gi_corrections=_refraction()), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, npt=bins, radial_range=None,
                                                azimuth_range=None))
    frozen = _freeze(plan, scan).integration_1d.azimuth_range
    assert frozen is not None
    held = _count(scan, 0.25, "qip", "qoop", GENEROUS["q"], frozen, refracted=True, npt=bins)
    every = _count(scan, 0.25, "qip", "qoop", GENEROUS["q"], GENEROUS["q"], refracted=True, npt=bins)
    assert held == every


def test_l4_an_interior_pose_extremum_is_inside_the_corrected_grid():
    """F: frames at 0.50, 0.25 and 0.50 degrees (the first and last alike): the corrected exit-angle map's vertical
    range covers the 0.25 degree frame's admitted pixels, which reach higher exit angles than either endpoint's."""
    scan = _scan((0.50, 0.25, 0.50))
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_1d=None)
    p2d = replace(plan.integration_2d, radial_range=None, azimuth_range=None)
    frozen = _freeze(replace(plan, integration_2d=p2d), scan).integration_2d
    for theta in (0.50, 0.25):
        held = _count(scan, theta, "exit_h", "exit_v", frozen.radial_range, frozen.azimuth_range, refracted=False)
        every = _count(scan, theta, "exit_h", "exit_v", GENEROUS["angle"], GENEROUS["angle"], refracted=False)
        assert held == every, theta


def test_l4_repeated_theta_with_different_frame_energy_changes_the_grid_and_live_memo():
    """A higher-energy frame at the same pose extends q, even after the base pose was memoized."""
    from xrd_tools.corrections.grazing import GICorrections
    from xrd_tools.corrections.optics import OpticalMaterial
    from xrd_tools.reduction.core import gi_extent_overreach
    from tests.core.test_gi_int_stack import ENERGY_EV

    pytest.importorskip("xrayutilities")
    film = OpticalMaterial(formula="Si", density_g_cm3=2.329)
    spec = GICorrections(film=film, refraction=True)
    plan = replace(_plan("q_total", gi_corrections=spec), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, radial_range=None), extra={
        **plan.extra, "energy_selection": {"energy_eV": ENERGY_EV, "frame_labels": [0, 1],
                                          "frame_energies_eV": [ENERGY_EV, 1.2 * ENERGY_EV]}})
    saved = _freeze(plan, _scan((0.25,)))
    scan = _scan((0.25, 0.25))
    union = _freeze(plan, scan)
    assert union.integration_1d.radial_range[1] > 1.15 * saved.integration_1d.radial_range[1]
    assert gi_extent_overreach(union, scan, labels=(0, 1)) == {}
    known = {}
    assert gi_extent_overreach(saved, scan, labels=(0,), known=known) == {}
    assert gi_extent_overreach(saved, scan, labels=(1,), known=known) == {"q_total": (1,)}


def test_l4_overreach_reports_each_outside_pose_in_a_long_suffix():
    from xrd_tools.reduction.core import gi_extent_overreach

    plan = replace(_plan("exit_angle", gi_corrections=_optical()), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, radial_range=None, azimuth_range=None))
    frozen = _freeze(plan, _scan((0.5,)))
    scan = _scan(tuple(np.linspace(0.10, 0.30, 9)))
    labels = tuple(range(9))
    assert gi_extent_overreach(frozen, scan, labels=labels) == {"exit_angle": labels}


def test_l4_qip_qoop_radial_window_alias_has_the_same_orthogonal_support():
    scan = _scan((0.25,))
    plan = replace(_plan("q_ip", "qip_qoop", gi_corrections=_refraction()), integration_1d=None)
    p2d = replace(plan.integration_2d, radial_range=(1.5, 2.0), azimuth_range=None)
    alias = _freeze(replace(plan, integration_2d=p2d), scan)
    explicit = _freeze(replace(plan, integration_2d=replace(p2d, radial_range=None, extra={
        **p2d.extra, "x_range": p2d.radial_range})), scan)
    assert alias.integration_2d.extra["y_range"] == explicit.integration_2d.extra["y_range"]


def test_l4_qip_qoop_grid_matches_each_axis_units_independently():
    scan = _scan((0.25,))
    plan = replace(_plan("q_ip", "qip_qoop", gi_corrections=_refraction()), integration_1d=None)
    p2d = replace(plan.integration_2d, radial_range=None, azimuth_range=None)
    angstrom = _freeze(replace(plan, integration_2d=p2d), scan).integration_2d.extra
    mixed = _freeze(replace(plan, integration_2d=replace(p2d, unit="qip_nm^-1")), scan).integration_2d.extra
    assert mixed["x_range"] == pytest.approx(np.asarray(angstrom["x_range"]) * 10)
    assert mixed["y_range"] == angstrom["y_range"]


def test_l4_static_invalid_dark_and_flat_have_the_same_support_as_the_plan_mask():
    scan = _scan((0.25,))
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_1d=None)
    plan = replace(plan, integration_2d=replace(plan.integration_2d, radial_range=None, azimuth_range=None))
    shape = scan.integrator.detector.shape
    mask = np.zeros(shape, dtype=bool)
    mask[-40:] = True
    dark, flat = np.zeros(shape), np.ones(shape)
    dark[-40:-20] = np.nan
    flat[-20:] = np.nan
    reference = _freeze(replace(plan, mask=mask), scan).integration_2d
    corrected = _freeze(replace(plan, dark=dark, flat=flat), scan).integration_2d
    assert corrected.radial_range == reference.radial_range
    assert corrected.azimuth_range == reference.azimuth_range


def test_l4_a_measured_q_ip_keeps_its_scout_grid_beside_a_corrected_primary_and_companion():
    """F/P: under refraction alone the measured q_ip profile keeps exactly the scout freeze an uncorrected Run gives
    (P), while the refracted q_ip-q_oop primary and q-chi companion hold every admitted pixel at each pose of a
    0.25, 0.50, 0.25 degree scan on coarse grids (F); each corrected axis records its origin."""
    from xrd_tools.reduction.core import COMPANION_RANGES_2D
    scan = _scan((0.25, 0.50, 0.25))
    base = _plan("q_ip", "qip_qoop")
    base = replace(base, integration_1d=replace(base.integration_1d, npt=12, radial_range=None),
                   integration_2d=replace(base.integration_2d, npt_rad=8, npt_azim=8, radial_range=None,
                                          azimuth_range=None),
                   extra={**base.extra, "enabled_modes_2d": ("qip_qoop", "q_chi")})
    measured = _freeze(base, _scan((0.25, 0.50, 0.25)))
    corrected = _freeze(replace(base, gi_corrections=_refraction()), scan)
    assert corrected.integration_1d.radial_range == measured.integration_1d.radial_range
    primary = corrected.integration_2d
    companion = corrected.extra[COMPANION_RANGES_2D]["q_chi"]
    for theta in (0.25, 0.50):
        assert _count(scan, theta, "qip", "qoop", primary.extra["x_range"], primary.extra["y_range"],
                      refracted=True, npt=8) == _count(scan, theta, "qip", "qoop", GENEROUS["q"], GENEROUS["q"],
                                                       refracted=True, npt=8), theta
        assert _count(scan, theta, "qtot", "chi", companion["radial_range"], companion["azimuth_range"],
                      refracted=True, npt=8) == _count(scan, theta, "qtot", "chi", GENEROUS["q"],
                                                       GENEROUS["angle"], refracted=True, npt=8), theta


def test_l4_the_corrected_axes_record_their_origin():
    """F: the frozen plan names each corrected axis's origin (admitted support), the companion's under its mode, and
    leaves the measured output's unnamed."""
    from xrd_tools.reduction.core import GI_RANGE_ORIGINS
    base = _plan("q_ip", "qip_qoop")
    base = replace(base, integration_1d=replace(base.integration_1d, radial_range=None),
                   integration_2d=replace(base.integration_2d, radial_range=None, azimuth_range=None),
                   extra={**base.extra, "enabled_modes_2d": ("qip_qoop", "q_chi")})
    origins = _freeze(replace(base, gi_corrections=_refraction()), _scan((0.25,))).extra[GI_RANGE_ORIGINS]
    assert origins == {"2d": {"x_range": "admitted_support", "y_range": "admitted_support"},
                       "2d:q_chi": {"radial_range": "admitted_support", "azimuth_range": "admitted_support"}}


def test_l4_no_admitted_pixel_at_any_pose_refuses_the_freeze_by_name():
    """F: at 20 degrees the whole detector is below the horizon: the corrected freeze refuses, naming the output."""
    from xrd_tools.reduction.core import GIFreezeError
    plan = replace(_plan("q_oop", "qip_qoop", gi_corrections=_refraction()), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, azimuth_range=None))
    with pytest.raises(GIFreezeError, match="no pixel of the corrected q_oop output is admitted"):
        _freeze(plan, _scan((20.0,)))


def test_l4_an_authored_window_clips_as_requested_and_never_refuses():
    """F: an authored q_ip window on a refracted q_oop profile: the automatic q_oop range holds every admitted pixel
    inside the window (and only that support)."""
    scan = _scan((0.25,))
    plan = replace(_plan("q_oop", "qip_qoop", gi_corrections=_refraction()), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, npt=10, radial_range=(-0.3, 0.3),
                                                azimuth_range=None))
    frozen = _freeze(plan, scan).integration_1d.azimuth_range
    window = (-0.3, 0.3)
    assert _count(scan, 0.25, "qip", "qoop", window, frozen, refracted=True, npt=10) == _count(
        scan, 0.25, "qip", "qoop", window, GENEROUS["q"], refracted=True, npt=10)


def test_l4_the_corrected_grid_holds_the_next_pose_s_boundary_pixels():
    """F: the horizon cuts the detector between pixel rows, and any change of pose moves the first admitted row by a
    fraction of a pixel (0.25 to 0.2501 degrees lowers the lowest admitted exit angle by 9e-5 degrees). A corrected
    grid frozen at 0.25 degrees holds every admitted pixel at 0.2501 and 0.40 degrees, and frames there reach nothing
    beyond it; a frame at 0.10 degrees does (its top rows climb 0.15 degrees, over two pixels)."""
    scan = _scan((0.25,))
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, radial_range=None, azimuth_range=None))
    frozen = _freeze(plan, scan)
    vertical = frozen.integration_1d.azimuth_range
    for theta in (0.2501, 0.40):  # the exact range (the Cython engine would fold a lower sliver into bin 0)
        held = _count(scan, theta, "exit_h", "exit_v", GENEROUS["angle"], vertical, refracted=False, engine="python")
        every = _count(scan, theta, "exit_h", "exit_v", GENEROUS["angle"], GENEROUS["angle"], refracted=False,
                       engine="python")
        assert held == every, theta
    from xrd_tools.reduction.core import gi_extent_overreach
    later = _scan((0.2501, 0.40, 0.10))
    assert gi_extent_overreach(frozen, later, labels=(0, 1)) == {}
    assert gi_extent_overreach(frozen, later, labels=(0, 1, 2)) == {"exit_angle": (2,)}


def _scan_with_unknown_middle(angles):
    """A scan whose middle frame has no incidence motor value."""
    from tests.core.test_gi_int_stack import _image
    from xrd_tools.reduction import Frame, Scan
    base = _scan(angles)
    frames = [Frame(index, image=_image(index), metadata={} if index == 1 else {"th": angle})
              for index, angle in enumerate(angles)]
    return Scan("gi", frames, poni=base.poni, integrator=base.integrator)


def test_l4_a_frame_without_its_incidence_is_left_to_its_reduction():
    """F (L4's invalid-scout clause, valid continuation): a frame whose incidence motor has no value does not refuse
    the corrected grid, which is the one its valid frames give; that frame is left to its own reduction."""
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_1d=None)
    plan = replace(plan, integration_2d=replace(plan.integration_2d, radial_range=None, azimuth_range=None))
    with_gap = _freeze(plan, _scan_with_unknown_middle((0.25, 0.30, 0.50))).integration_2d
    valid = _freeze(plan, _scan((0.25, 0.50))).integration_2d
    assert (with_gap.radial_range, with_gap.azimuth_range) == (valid.radial_range, valid.azimuth_range)


def test_l4_no_frame_with_an_incidence_refuses_the_freeze_by_name():
    """F: when no frame has an incidence the corrected grid refuses, naming the motor."""
    from xrd_tools.reduction import Frame, Scan
    from xrd_tools.reduction.core import GIFreezeError
    from tests.core.test_gi_int_stack import _image
    base = _scan((0.25,))
    scan = Scan("gi", [Frame(0, image=_image(0), metadata={})], poni=base.poni, integrator=base.integrator)
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_1d=None)
    plan = replace(plan, integration_2d=replace(plan.integration_2d, radial_range=None, azimuth_range=None))
    with pytest.raises(GIFreezeError, match="no frame of this scan has a grazing-incidence angle.*'th'"):
        _freeze(plan, scan)


def test_l4_each_frozen_range_stays_in_its_axis_domain():
    """F: the pixel margin may step past an axis's domain; a magnitude starts at zero at most and an angle stays within
    one turn, as the scout freeze clamps them; signed q axes are left alone."""
    from xrd_tools.reduction.core import _gi_clamped
    assert _gi_clamped("q_total", {"radial_range": (-0.001, 2.0)}) == {"radial_range": (0.0, 2.0)}
    assert _gi_clamped("q_chi", {"radial_range": (-0.002, 1.5), "azimuth_range": (-181.0, 95.0)}) == {
        "radial_range": (0.0, 1.5), "azimuth_range": (-180.0, 95.0)}
    assert _gi_clamped("exit_angles", {"radial_range": (-190.0, 190.0)}) == {"radial_range": (-180.0, 180.0)}
    assert _gi_clamped("q_oop", {"azimuth_range": (-0.01, 0.5)}) == {"azimuth_range": (-0.01, 0.5)}


def test_l4_the_live_overreach_evaluates_each_pose_once_with_its_memo(monkeypatch):
    """F (before milestone A): with the caller's memo a repeated pose is answered without evaluating it again (a Live
    session at a fixed incidence paid 1.6 s a poll at 9.4 Mpixel, three corrected outputs) and the answers equal the
    unmemoized ones, a pose beyond the grid included."""
    from xrd_tools.reduction import core
    scan = _scan((0.25,))
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_2d=None)
    plan = replace(plan, integration_1d=replace(plan.integration_1d, radial_range=None, azimuth_range=None))
    frozen = _freeze(plan, scan)
    later = _scan((0.40, 0.40, 0.10, 0.40))
    expected = [core.gi_extent_overreach(frozen, later, labels=(label,)) for label in range(4)]
    assert expected == [{}, {}, {"exit_angle": (2,)}, {}]
    calls = []
    original = core.gi_admitted_extents

    def counted(*args, **kwargs):
        calls.append(tuple(kwargs["poses"]))
        return original(*args, **kwargs)
    monkeypatch.setattr(core, "gi_admitted_extents", counted)
    known = {}
    assert [core.gi_extent_overreach(frozen, later, labels=(label,), known=known) for label in range(4)] == expected
    base_wavelength = scan.integrator.wavelength
    first, outside = (0.40, base_wavelength, None), (0.10, base_wavelength, None)
    assert calls == [(first,), (outside,)]  # 0.40 evaluated once, then served from the memo
    assert known == {first: frozenset(), outside: frozenset({"exit_angle"})}


def _stop_after(monkeypatch, poses_before_stop):
    """Count each pose the extent owner starts (one fiber integrator a pose) and raise the Stop flag after
    ``poses_before_stop`` of them."""
    from xrd_tools.integrate import gid
    started, flag = [], {"stop": False}
    original = gid._fiber_from_integrator

    def counted(*args, **kwargs):
        started.append(kwargs.get("incident_angle"))
        if len(started) >= poses_before_stop:
            flag["stop"] = True
        return original(*args, **kwargs)
    monkeypatch.setattr(gid, "_fiber_from_integrator", counted)
    return started, (lambda: flag["stop"])


def _corrected_auto_exit_plan():
    plan = replace(_plan("exit_angle", "exit_angles", gi_corrections=_optical()), integration_2d=None)
    return replace(plan, integration_1d=replace(plan.integration_1d, radial_range=None, azimuth_range=None))


def test_choice8_stop_between_poses_ends_the_corrected_freeze_before_the_next_pose(monkeypatch):
    """F (choice 8, Codex: "Check for cancellation between pose/energy states and output projections. Let the current
    native calculation finish, then stop before starting another one"): a Stop raised during the first of three
    distinct poses ends the freeze with ``GIFreezeCancelled`` before the second pose starts; without one all three
    run."""
    from xrd_tools.reduction.core import GIFreezeCancelled, _apply_gi_freeze_policy
    scan, plan = _scan((0.20, 0.25, 0.30)), _corrected_auto_exit_plan()
    started, stop = _stop_after(monkeypatch, 1)
    with pytest.raises(GIFreezeCancelled):
        _apply_gi_freeze_policy(plan, scan, freeze_policy="scout_union", fi=None, initial_incident_angle=None,
                                cancelled=stop)
    assert len(started) == 1
    started.clear()
    _apply_gi_freeze_policy(plan, scan, freeze_policy="scout_union", fi=None, initial_incident_angle=None,
                            cancelled=lambda: False)
    assert len(started) == 3


def test_choice8_a_stop_during_the_last_pose_opens_no_writer_and_starts_no_worker(monkeypatch):
    """F (choice 8): a Stop that arrives during the freeze's last pose (after the loop's last check) still ends the
    session's construction with ``GIFreezeCancelled``: the sink never begins, no worker starts."""
    from xrd_tools.reduction import core
    from xrd_tools.reduction.core import GIFreezeCancelled, ReductionSession
    scan, plan = _scan((0.20, 0.25)), _corrected_auto_exit_plan()
    started, stop = _stop_after(monkeypatch, 2)
    begun, workers = [], []

    class Sink:
        def begin(self, *args):
            begun.append(args)

        def write(self, *args):
            raise AssertionError("no frame is written")

        def finish(self, *args):
            pass
    monkeypatch.setattr(core.ReductionSession, "_start_workers", lambda self: workers.append(1) or 1)
    with pytest.raises(GIFreezeCancelled):
        ReductionSession(plan, scan, Sink(), gi_freeze_mode="scout_union", gi_freeze_cancelled=stop)
    assert len(started) == 2 and begun == [] and workers == []


def test_choice8_the_append_extent_check_stops_between_poses(monkeypatch):
    """F (choice 8): a reopened Append's pre-write extent check over new poses honours Stop between them."""
    from xrd_tools.reduction import core
    from xrd_tools.reduction.core import GIFreezeCancelled
    frozen = _freeze(_corrected_auto_exit_plan(), _scan((0.25,)))
    later = _scan((0.40, 0.30, 0.10))
    started, stop = _stop_after(monkeypatch, 1)
    with pytest.raises(GIFreezeCancelled):
        core.gi_extent_refusal(frozen, later, write_labels=(0, 1, 2), cancelled=stop)
    assert len(started) == 1


def test_choice8_a_caller_s_cancel_token_keeps_its_own_outcome(monkeypatch):
    """P (choice 8, the advisor's check): the freeze asks only the caller's freeze Stop. A session given a cancel token
    already set (an external operation's, a replay's) still constructs, pinned ranges or not, and ends in its own
    cancelled outcome, never ``GIFreezeCancelled`` from its constructor."""
    from xrd_tools.reduction.core import CancelToken, ReductionSession
    scan = _scan((0.20, 0.25))
    for plan in (_corrected_auto_exit_plan(), _plan("exit_angle", "exit_angles")):
        session = ReductionSession(plan, scan, None, gi_freeze_mode="scout_union",
                                   cancel_token=CancelToken(cancelled=True))
        session.finish(raise_on_failure=False)
