"""GI-APPEND-AXIS (codex/DESIGN-GI-APPEND-AXES.md, signed off 2026-11-28): binding a saved GI grid into a plan.

A6: an adopted plan has nothing left to freeze, under either freeze policy, so no frame is read or scouted. The exact
rebuild of a companion's ranges from its float32 centers (the stack writer compares axes bit for bit), its refusals.
"""
from __future__ import annotations

import numpy as np
import pytest

from xrd_tools.core.containers import PONI
from xrd_tools.integrate.calibration import poni_to_integrator
from xrd_tools.reduction import Frame, GIMode, Integration1DPlan, Integration2DPlan, NexusSink, ReductionPlan, Scan
from xrd_tools.reduction import run_reduction

SHAPE = (195, 487)


def _scan(thetas, *, loadable=True):
    poni = PONI(dist=0.15, poni1=0.012, poni2=0.04, wavelength=1.0e-10, detector="Pilatus100k")
    rng = np.random.default_rng(9)
    frames = []
    for index, theta in enumerate(thetas):
        if loadable:
            frames.append(Frame(index, image=rng.poisson(60, SHAPE).astype(float) + 5.0, metadata={"th": theta}))
        else:
            def refuse(_frame):
                raise AssertionError("an adopted grid must not read a frame")
            frames.append(Frame(index, metadata={"th": theta}, loader=refuse))
    return Scan("gi", frames, poni=poni, integrator=poni_to_integrator(poni))


def _auto_plan():
    return ReductionPlan(
        integration_1d=Integration1DPlan(npt=40, unit="q_A^-1", radial_range=(-2.0, 2.0)),  # authored q_ip window
        integration_2d=Integration2DPlan(npt_rad=30, npt_azim=24, unit="qip_A^-1"),
        gi=GIMode(incidence_motor="th", mode_1d="q_oop", mode_2d="qip_qoop"),
        extra={"enabled_modes_2d": ("qip_qoop", "q_chi")})


def _saved_output(tmp_path):
    path = tmp_path / "saved.nexus"
    result = run_reduction(_auto_plan(), _scan((0.25, 0.5)), NexusSink(path, overwrite=True, flush_every=None),
                           executor=1, gi_freeze_mode="scout_union")
    assert not result.failed, result.error
    return path


@pytest.mark.parametrize("policy", ["scout_union", "first_frame"])
def test_a6_an_adopted_grid_leaves_nothing_to_freeze_under_either_policy(tmp_path, policy):
    from xrd_tools.io.gi_grid import read_saved_gi_grid
    from xrd_tools.reduction.core import (
        COMPANION_RANGES_2D, _apply_gi_freeze_policy, _gi_1d_freeze_key, _gi_2d_freeze_keys, bind_saved_gi_grid,
    )
    bound = bind_saved_gi_grid(_auto_plan(), read_saved_gi_grid(_saved_output(tmp_path)))
    assert _gi_1d_freeze_key(bound) is None and _gi_2d_freeze_keys(bound) == set()
    assert set(bound.extra[COMPANION_RANGES_2D]["q_chi"]) == {"radial_range", "azimuth_range"}
    assert bound.integration_1d.radial_range == (-2.0, 2.0)  # the authored window stays as requested
    # no frame is read: the scan's loaders refuse
    assert _apply_gi_freeze_policy(bound, _scan((0.25, 0.25), loadable=False), freeze_policy=policy, fi=None,
                                   initial_incident_angle=0.25) == bound


def test_a_companion_range_rebuilds_exactly_or_refuses():
    from xrd_tools.reduction.core import _bounds_from_centers, _cython_histogram_centers
    rng = np.random.default_rng(4)
    for low, high, count in ((-0.0026273803669, 1.5874765812098, 30), (-178.74595820904, 177.3414792607, 24),
                             (-0.7251206238671599, 0.409206646028326, 40), (0.3, 4.2, 1000)):
        saved = _cython_histogram_centers((low, high), count)
        rebuilt = _bounds_from_centers(saved, "cython")
        assert rebuilt is not None and np.array_equal(_cython_histogram_centers(rebuilt, count), saved)
    for _ in range(20):  # random grids, including ones crossing zero
        low = float(rng.uniform(-3, 1))
        high = low + float(rng.uniform(0.01, 4))
        count = int(rng.integers(2, 600))
        saved = _cython_histogram_centers((low, high), count)
        rebuilt = _bounds_from_centers(saved, "cython")
        assert rebuilt is not None and np.array_equal(_cython_histogram_centers(rebuilt, count), saved)
    single = _cython_histogram_centers((0.5, 1.5), 1)
    assert _bounds_from_centers(single, "cython") is None  # one bin fixes no width
    assert _bounds_from_centers(_cython_histogram_centers((0.5, 1.5), 30), "splitpixel") is None  # another engine


def test_a4_the_clipping_report_compares_new_poses_with_the_saved_endpoints(tmp_path):
    """His legacy coverage policy (2026-11-28): the report names the outputs and frames whose pose reaches more than half
    a bin past the saved endpoints' extent, from geometry alone; a repeated or nearby pose says nothing."""
    from xrd_tools.io.gi_grid import read_saved_gi_grid
    from xrd_tools.reduction.core import bind_saved_gi_grid, gi_grid_clipping
    auto = ReductionPlan(integration_1d=Integration1DPlan(npt=40, unit="q_A^-1", radial_range=(-2.0, 2.0)),
                         gi=GIMode(incidence_motor="th", mode_1d="exit_angle", mode_2d="qip_qoop"))
    path = tmp_path / "exit.nexus"
    result = run_reduction(auto, _scan((0.25, 0.5)), NexusSink(path, overwrite=True, flush_every=None), executor=1,
                           gi_freeze_mode="scout_union")
    assert not result.failed, result.error
    saved = read_saved_gi_grid(path)
    bound = bind_saved_gi_grid(auto, saved)

    def clipping(thetas):
        return gi_grid_clipping(auto, bound, _scan(thetas, loadable=False), saved, saved_labels=(0, 1),
                                write_labels=(2,))
    assert clipping((0.25, 0.5, 0.25)) == {} and clipping((0.25, 0.5, 0.1)) == {}
    assert clipping((0.25, 0.5, 2.0)) == {"exit_angle": (2,)}
