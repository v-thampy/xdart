"""RSM-3D-REGION-WINDOW-1229 item 6 frozen rows: which trust-region solver a region fit takes at the point cap.

His pick "Standard solver to cap": "One peak, at any box size up to the 100,000-point cap, uses the standard solver ...
Fits of two or three peaks in large boxes keep today's solver. The point cap stays the same." Measured on his recorded
result: the low-memory (LSMR) path ran to the 1,400-evaluation limit where the exact solver converged in 42 evaluations.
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
    return region._fit_region(data, axes, seeds=seeds, profile=profile, background="linear", mask=None, sigma=None,
                              transform=None, physical_reason=None, cancel_token=None)


@pytest.mark.parametrize("profile", ["gaussian", "lorentzian2", "pseudovoigt"])
def test_x2_one_peak_at_the_point_cap_takes_the_exact_solver(monkeypatch, profile):
    taken = _solvers(monkeypatch)
    centres = [(-0.3, 0.1, 0.2)]
    axes, data = _peaks((50, 50, 40), centres)
    assert data.size == region.MAX_POINTS
    _fit(axes, data, centres, profile)
    assert taken == ["exact"], taken


def test_x3_three_peaks_in_a_box_at_the_cap_keep_the_low_memory_solver(monkeypatch):
    taken = _solvers(monkeypatch)
    centres = [(-0.3, 0.1, 0.2), (0.35, -0.25, -0.1), (0.05, 0.4, -0.45)]
    axes, data = _peaks((46, 46, 46), centres)
    _fit(axes, data, centres, "gaussian")
    assert taken == ["lsmr"], taken
