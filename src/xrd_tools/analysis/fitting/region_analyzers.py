"""Region-fit analyzers for the analysis runner (headless, Qt-free). FIT-TOOLS-2026-10 H4/H5.

They implement :class:`xrd_tools.analysis.runner.Analyzer` (``kind``, ``unit = "frame"``, ``analyze``) for the 2-D
and 3-D region fits of :mod:`xrd_tools.analysis.fitting.region`. A runner input is 1-D by design, so a region
travels on ``AnalysisInput.metadata`` under :data:`REGION_2D_KEY` / :data:`REGION_3D_KEY` as a detached
:class:`Region2DInput` / :class:`Region3DInput` (the hosts build it from their fit-input snapshot). The outcome's
``params`` are :meth:`RegionFitOutcome.flat_params` (keys carry the stable seed IDs, so a batch's columns stay
aligned); ``overlay`` is None (a region outcome carries its own axes, units, shape order and validity mask); the
:class:`RegionFitOutcome` itself is ``result.payload``. A refusal or failure is an inert ``ok=False`` outcome.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import threading

import numpy as np

from xrd_tools.analysis.fitting.region import (
    PeakSeed, RegionAxis, RegionFitCancelled, RegionFitRefused, fit_2d_region, fit_3d_region,
)
from xrd_tools.analysis.plans import AnalysisResult
from xrd_tools.analysis.runner import AnalysisInput, AnalysisOutcome

__all__ = [
    "REGION_2D_KEY", "REGION_3D_KEY", "Region2DFitAnalyzer", "Region2DInput", "Region3DFitAnalyzer",
    "Region3DInput",
]

REGION_2D_KEY = "fit_region_2d"
REGION_3D_KEY = "fit_region_3d"


@dataclass(frozen=True, slots=True)
class Region2DInput:
    """A detached 2-D region in ``(x, y)`` data order; ``mask`` True excludes; ``sigma`` admitted or None;
    ``reciprocal_transform`` the plane's 3x2 metric columns (native -> Cartesian Q) or None."""

    data: np.ndarray
    x: RegionAxis
    y: RegionAxis
    mask: np.ndarray | None = None
    sigma: np.ndarray | None = None
    reciprocal_transform: np.ndarray | None = None
    reciprocal_reason: str = ""


@dataclass(frozen=True, slots=True)
class Region3DInput:
    """A detached 3-D region (axis order) with its optional reciprocal transform (native -> Cartesian Q)."""

    data: np.ndarray
    axes: tuple[RegionAxis, RegionAxis, RegionAxis]
    mask: np.ndarray | None = None
    sigma: np.ndarray | None = None
    reciprocal_transform: np.ndarray | None = None
    orthonormal: bool = False
    reciprocal_reason: str = ""


def _run(label: str, region, expected: type, key: str, fit) -> AnalysisOutcome:
    if type(region) is not expected:
        return AnalysisOutcome(label, ok=False, message=f"no {expected.__name__} on metadata[{key!r}]")
    try:
        outcome = fit(region)
    except (RegionFitRefused, RegionFitCancelled, ValueError) as error:
        return AnalysisOutcome(label, ok=False, message=str(error))
    if outcome.physical_reason and region.reciprocal_reason:
        outcome = replace(outcome, physical_reason=region.reciprocal_reason.split(":", 1)[0])
    if not outcome.diagnostics.success:
        return AnalysisOutcome(label, ok=False, message=outcome.diagnostics.message,
                               result=AnalysisResult(kind=key, payload=outcome))
    # Only fitted, available values belong in the trend and CSV.
    available = tuple((name, estimate, unit) for name, estimate, unit in outcome._flat_items() if estimate is not None)
    result = AnalysisOutcome(
        label=label, ok=True, params=outcome.flat_params(), overlay=None,
        result=AnalysisResult(kind=key, payload=outcome), message=outcome.diagnostics.message,
        parameter_values={name: estimate.value for name, estimate, _unit in available},
        parameter_errors={name: estimate.stderr for name, estimate, _unit in available},
        parameter_units={name: unit for name, _estimate, unit in available},
    )
    return result


@dataclass
class Region2DFitAnalyzer:
    """Frame-unit 2-D region fit: rotated peaks (declared seeds) plus a plane."""

    seeds: Sequence[PeakSeed] = field(default_factory=tuple)
    profile: str = "gaussian"
    background: str = "linear"
    use_uncertainties: bool = False
    kind: str = "peak_fit_2d"
    unit: str = "frame"
    cancel_token: threading.Event | None = None

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        region = (inp.metadata or {}).get(REGION_2D_KEY)

        def fit(item: Region2DInput):
            if self.use_uncertainties and item.sigma is None:
                raise RegionFitRefused("WEIGHTS_UNUSABLE", "the input carries no admitted uncertainties")
            return fit_2d_region(item.data, item.x, item.y, seeds=tuple(self.seeds), profile=self.profile,
                                 background=self.background, mask=item.mask,
                                 sigma=item.sigma if self.use_uncertainties else None,
                                 reciprocal_transform=item.reciprocal_transform, cancel_token=self.cancel_token)

        return _run(inp.label, region, Region2DInput, REGION_2D_KEY, fit)

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError("Region2DFitAnalyzer is frame-unit; the runner calls analyze() per input.")


@dataclass
class Region3DFitAnalyzer:
    """Frame-unit 3-D region fit: one to three seeded peaks (``profile``) plus an affine background."""

    seeds: Sequence[PeakSeed] = field(default_factory=tuple)
    profile: str = field(default="gaussian", kw_only=True)
    background: str = "linear"
    use_uncertainties: bool = False
    kind: str = "peak_fit_3d"
    unit: str = "frame"
    cancel_token: threading.Event | None = None

    def analyze(self, inp: AnalysisInput) -> AnalysisOutcome:
        region = (inp.metadata or {}).get(REGION_3D_KEY)

        def fit(item: Region3DInput):
            if self.use_uncertainties and item.sigma is None:
                raise RegionFitRefused("WEIGHTS_UNUSABLE", "the input carries no admitted uncertainties")
            return fit_3d_region(item.data, item.axes, seeds=tuple(self.seeds), profile=self.profile,
                                 background=self.background,
                                 mask=item.mask, sigma=item.sigma if self.use_uncertainties else None,
                                 reciprocal_transform=item.reciprocal_transform, orthonormal=item.orthonormal,
                                 cancel_token=self.cancel_token)

        return _run(inp.label, region, Region3DInput, REGION_3D_KEY, fit)

    def analyze_scan(self, inputs: Sequence[AnalysisInput]) -> AnalysisOutcome:
        raise NotImplementedError("Region3DFitAnalyzer is frame-unit; the runner calls analyze() per input.")
