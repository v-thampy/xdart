"""A single peak uses the exact trust-region solver up to the point cap.

Large fits with multiple peaks keep their existing low-memory solver.
"""
import numpy as np
import pytest
import scipy.optimize

from xrd_tools.analysis.fitting import region


def _solvers(monkeypatch):
    """The trust-region solver of each least-squares solve the region fit asks for."""
    taken = []
    solve = scipy.optimize.least_squares

    def recording(*args, **kwargs):
        taken.append(kwargs.get("tr_solver"))
        return solve(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "least_squares", recording)
    return taken


def _peaks(shape, centres):
    axes = [region.RegionAxis(name, np.linspace(-1.0, 1.0, size)) for name, size in zip("hkl", shape)]
    grid = np.meshgrid(*(axis.values for axis in axes), indexing="ij")
    data = 5.0 + 0.5 * grid[0]
    for centre in centres:
        data = data + 400.0 * np.exp(-0.5 * sum(((g - c) / 0.08) ** 2 for g, c in zip(grid, centre)))
    return axes, data + np.random.default_rng(1229).normal(0.0, 1.0, data.shape)


def _fit(axes, data, centres, profile):
    seeds = tuple(region.PeakSeed(f"p{index + 1}", centre) for index, centre in enumerate(centres))
    return region.fit_3d_region(data, axes, seeds=seeds, profile=profile, background="linear")


@pytest.mark.parametrize("profile", ["gaussian", "lorentzian2", "pseudovoigt"])
def test_x2_one_peak_at_the_point_cap_takes_the_exact_solver(monkeypatch, profile):
    taken = _solvers(monkeypatch)
    centres = [(-0.3, 0.1, 0.2)]
    axes, data = _peaks((50, 50, 40), centres)
    assert data.size == region.MAX_POINTS
    _fit(axes, data, centres, profile)
    assert taken == ["exact"], taken


@pytest.mark.parametrize(
    ("shape", "components"),
    [
        pytest.param((40, 40, 35), 2, id="two-peaks-within-single-peak-jacobian-budget"),
        pytest.param((36, 35, 35), 3, id="three-peaks-within-single-peak-jacobian-budget"),
        pytest.param((46, 46, 46), 3, id="three-peaks-near-point-cap"),
    ],
)
def test_x3_large_multi_peak_fits_keep_the_low_memory_solver(monkeypatch, shape, components):
    taken = _solvers(monkeypatch)
    centres = [(-0.3, 0.1, 0.2), (0.35, -0.25, -0.1), (0.05, 0.4, -0.45)][:components]
    axes, data = _peaks(shape, centres)
    # The first two cases need 1,344,000 and 1,499,400 Jacobian elements. Both are above
    # the existing exact budget but below the budget that would admit one peak at the cap.
    _fit(axes, data, centres, "gaussian")
    assert taken == ["lsmr"], taken
