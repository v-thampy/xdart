"""Optical inputs for grazing-incidence corrections: a material's refractive index n = 1 - delta + i beta.

One immutable input, :class:`OpticalMaterial`, holds either a chemical **formula with a density** (delta
and beta then come from xrayutilities' tables at each energy) or **typed delta and beta with the energy
they hold at**. :func:`optical_constants` resolves it at an energy into :class:`OpticalConstants`, which
also carries the critical angle sqrt(2 delta) and the linear absorption coefficient 4 pi beta / lambda.

xrayutilities is optional here (on PyPI it is the ``[rsm]`` extra): typed delta and beta never import it,
and a formula without it refuses with a reason naming the fix. xrayutilities 1.7.12 builds its f1/f2
from Kissel's RTAB tables (``materials/database.py``), so CXRO (Henke) and NIST are independent
references for it. No material is inferred from a sample name and no crystal is looked up by name.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Any, Mapping

import numpy as np

#: h c in eV m (CODATA 2018), the one used by ``xrd_tools.core.energy``.
_HC_EV_M = 1.239841984e-6
#: Typed delta and beta apply to frames whose admitted energy is within this many eV of their reference
#: energy, inclusive (delta changes about 2e-4 per eV at 10 keV).
TYPED_ENERGY_TOLERANCE_EV = 1.0
#: Floating-point allowance on the inclusive tolerance, far below any real energy difference.
_TOLERANCE_ROUNDOFF_EV = 1.0e-9
#: Near-edge scan: each element's f2 sampled every 2 eV over E +/- 100 eV and fitted by a power law in E;
#: a log residual above 0.05 (about 5 %) flags an edge. Away from edges f2 follows the power law to well
#: below 1e-3 over the window (Si at 3 keV included); every edge probed gave at least 0.17 (Hf L2).
_EDGE_HALF_WINDOW_EV = 100.0
_EDGE_STEP_EV = 2.0
_EDGE_LOG_RESIDUAL = 0.05

ENERGY_POLICIES = ("literal", "acquisition")
_SCHEMA = "xdart.optical-material"
_VERSION = 1


class OpticalInputError(ValueError):
    """An optical input, energy or geometry the correction model cannot admit."""


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise OpticalInputError(f"{name} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise OpticalInputError(f"{name} must be a positive finite number")
    return number


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise OpticalInputError(f"{name} must be a finite number of at least 0")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise OpticalInputError(f"{name} must be a finite number of at least 0")
    return number


@dataclass(frozen=True)
class OpticalMaterial:
    """A film or substrate's optical input: formula + density, or typed delta and beta.

    ``density_g_cm3`` is shown and entered in g/cm3; xrayutilities takes kg/m3 (``density_kg_m3``).
    Typed values carry the energy they hold at. With ``energy_policy="acquisition"`` that energy is
    bound once, from the admitted acquisition selection of the target the Run writes
    (:meth:`bind_reference_energy`); ``"literal"`` keeps the energy the user typed.
    """

    formula: str | None = None
    density_g_cm3: float | None = None
    delta: float | None = None
    beta: float | None = None
    reference_energy_eV: float | None = None
    energy_policy: str = "literal"
    #: A predefined xrayutilities crystal by name, for historical GICorrectionStack records only (the adapter);
    #: new specs take a formula with a density, or typed delta and beta.
    crystal: str | None = None

    def __post_init__(self) -> None:
        formula_given = self.formula is not None or self.density_g_cm3 is not None
        typed_given = self.delta is not None or self.beta is not None
        if self.crystal is not None:
            if formula_given or typed_given or self.reference_energy_eV is not None or self.energy_policy != "literal":
                raise OpticalInputError("a historical crystal name takes no formula, density or typed values")
            if not isinstance(self.crystal, str) or not self.crystal.strip():
                raise OpticalInputError("the crystal name must be a non-empty text")
            object.__setattr__(self, "crystal", self.crystal.strip())
            return
        if formula_given and typed_given:
            raise OpticalInputError("give either a formula with a density, or delta and beta, not both")
        if not formula_given and not typed_given:
            raise OpticalInputError("an optical material needs a formula with a density, or delta and beta")
        if formula_given:
            if not isinstance(self.formula, str) or not self.formula.strip():
                raise OpticalInputError("the chemical formula must be a non-empty text")
            object.__setattr__(self, "formula", self.formula.strip())
            object.__setattr__(self, "density_g_cm3", _finite_positive(self.density_g_cm3, "the density (g/cm3)"))
            if self.reference_energy_eV is not None or self.energy_policy != "literal":
                raise OpticalInputError("a formula is evaluated at each frame's energy; it takes no reference energy")
            return
        object.__setattr__(self, "delta", _finite_nonnegative(self.delta, "delta"))
        object.__setattr__(self, "beta", _finite_nonnegative(self.beta, "beta"))
        if self.energy_policy not in ENERGY_POLICIES:
            raise OpticalInputError(f"unknown reference-energy policy {self.energy_policy!r}")
        if self.reference_energy_eV is None:
            if self.energy_policy == "literal":
                raise OpticalInputError("typed delta and beta need the energy they hold at (eV)")
        else:
            object.__setattr__(self, "reference_energy_eV",
                               _finite_positive(self.reference_energy_eV, "the reference energy (eV)"))

    @property
    def kind(self) -> str:
        """``"formula"``, ``"typed"``, or ``"crystal"`` (a historical record's predefined crystal)."""
        if self.crystal is not None:
            return "crystal"
        return "formula" if self.formula is not None else "typed"

    @property
    def density_kg_m3(self) -> float | None:
        return None if self.density_g_cm3 is None else self.density_g_cm3 * 1000.0

    def bind_reference_energy(self, energy_eV: float) -> "OpticalMaterial":
        """Bind an acquisition-default reference energy once; anything else returns ``self`` unchanged."""
        if self.kind != "typed" or self.energy_policy != "acquisition" or self.reference_energy_eV is not None:
            return self
        return replace(self, reference_energy_eV=_finite_positive(energy_eV, "the reference energy (eV)"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": _SCHEMA, "version": _VERSION, "formula": self.formula, "density_g_cm3": self.density_g_cm3,
            "delta": self.delta, "beta": self.beta, "reference_energy_eV": self.reference_energy_eV,
            "energy_policy": self.energy_policy, "crystal": self.crystal,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpticalMaterial":
        keys = {"schema", "version", "formula", "density_g_cm3", "delta", "beta", "reference_energy_eV",
                "energy_policy", "crystal"}
        if not isinstance(data, Mapping) or set(data) != keys:
            raise OpticalInputError("an optical-material record has an unsupported keyset")
        if data["schema"] != _SCHEMA or data["version"] != _VERSION:
            raise OpticalInputError("an optical-material record has an unsupported schema or version")
        return cls(formula=data["formula"], density_g_cm3=data["density_g_cm3"], delta=data["delta"],
                   beta=data["beta"], reference_energy_eV=data["reference_energy_eV"],
                   energy_policy=data["energy_policy"], crystal=data["crystal"])


@dataclass(frozen=True)
class OpticalConstants:
    """delta and beta of one material at one energy, with the derived optical scales."""

    delta: float
    beta: float
    energy_eV: float
    origin: str

    @property
    def wavelength_m(self) -> float:
        return _HC_EV_M / self.energy_eV

    @property
    def k0_per_m(self) -> float:
        return 2.0 * math.pi / self.wavelength_m

    @property
    def alpha_c_rad(self) -> float:
        """The critical angle sqrt(2 delta) (small-angle form, as xrayutilities' ``critical_angle``)."""
        return math.sqrt(2.0 * self.delta)

    @property
    def mu_per_m(self) -> float:
        """The linear absorption coefficient 4 pi beta / lambda."""
        return 4.0 * math.pi * self.beta / self.wavelength_m


_XU_REFUSAL = ("Computing optical constants from a formula needs xrayutilities (conda install, or pip install "
               "xdart[rsm]); type delta and beta instead.")


def _xrayutilities():
    try:
        import xrayutilities as xu  # noqa: PLC0415
    except ImportError as exc:
        raise OpticalInputError(_XU_REFUSAL) from exc
    if xu is None:  # an import blocked through sys.modules
        raise OpticalInputError(_XU_REFUSAL)
    return xu


@lru_cache(maxsize=256)
def _formula_constants(formula: str, density_kg_m3: float, energy_eV: float) -> tuple[float, float, str]:
    xu = _xrayutilities()
    try:
        material = xu.materials.Amorphous(formula, density_kg_m3)
        delta = float(material.delta(energy_eV))
        beta = float(material.ibeta(energy_eV))
    except Exception as exc:  # xrayutilities raises plain errors for an unparsable formula
        raise OpticalInputError(f"xrayutilities cannot evaluate the formula {formula!r}: {exc}") from exc
    if not (math.isfinite(delta) and math.isfinite(beta)) or delta < 0.0 or beta < 0.0:
        raise OpticalInputError(f"xrayutilities gave unusable optical constants for {formula!r} at {energy_eV} eV")
    origin = (f"xrayutilities {xu.__version__} (Kissel RTAB tables): {formula}, "
              f"{density_kg_m3 / 1000.0:g} g/cm3, {energy_eV:g} eV")
    return delta, beta, origin


@lru_cache(maxsize=64)
def _crystal_constants(name: str, energy_eV: float) -> tuple[float, float, str]:
    xu = _xrayutilities()
    material = getattr(xu.materials, name, None)
    if material is None or not hasattr(material, "delta"):
        raise OpticalInputError(f"{name!r} is not a predefined xrayutilities material; give a formula and density")
    delta, beta = float(material.delta(energy_eV)), float(material.ibeta(energy_eV))
    return delta, beta, f"xrayutilities {xu.__version__} (Kissel RTAB tables): predefined {name}, {energy_eV:g} eV"


def optical_constants(material: OpticalMaterial, energy_eV: float) -> OpticalConstants:
    """Resolve ``material`` at ``energy_eV`` (a frame's admitted energy, in eV)."""
    energy = _finite_positive(energy_eV, "the energy (eV)")
    if material.kind == "crystal":
        delta, beta, origin = _crystal_constants(material.crystal, energy)
        return OpticalConstants(delta=delta, beta=beta, energy_eV=energy, origin=origin)
    if material.kind == "formula":
        delta, beta, origin = _formula_constants(material.formula, material.density_kg_m3, energy)
        return OpticalConstants(delta=delta, beta=beta, energy_eV=energy, origin=origin)
    if material.reference_energy_eV is None:
        raise OpticalInputError("typed delta and beta have no reference energy yet; it binds from the Run's "
                                "admitted acquisition energy")
    difference = abs(energy - material.reference_energy_eV)
    if difference > TYPED_ENERGY_TOLERANCE_EV + _TOLERANCE_ROUNDOFF_EV:
        raise OpticalInputError(
            f"typed delta and beta hold at {material.reference_energy_eV:g} eV; this frame is at {energy:g} eV "
            f"({difference:g} eV away, more than {TYPED_ENERGY_TOLERANCE_EV:g} eV): type values for this energy "
            "or give a formula and density")
    return OpticalConstants(delta=material.delta, beta=material.beta, energy_eV=energy,
                            origin=f"typed at {material.reference_energy_eV:g} eV")


def near_absorption_edge(material: OpticalMaterial, energy_eV: float) -> bool | None:
    """Whether any element of a formula has an absorption edge within 100 eV of ``energy_eV``.

    The scan samples each element's f2 (xrayutilities) every 2 eV over the window, fits a power law in E
    and flags a log residual above 0.05: tabulated values there are estimates. Typed optics return
    ``None`` (no formula to scan).
    """
    if material.kind != "formula":
        return None
    energy = _finite_positive(energy_eV, "the energy (eV)")
    xu = _xrayutilities()
    try:
        base = xu.materials.Amorphous(material.formula, material.density_kg_m3).base
    except Exception as exc:
        raise OpticalInputError(f"xrayutilities cannot parse the formula {material.formula!r}: {exc}") from exc
    grid = np.arange(max(energy - _EDGE_HALF_WINDOW_EV, _EDGE_STEP_EV), energy + _EDGE_HALF_WINDOW_EV + _EDGE_STEP_EV / 2,
                     _EDGE_STEP_EV)
    design = np.vstack([np.log(grid), np.ones_like(grid)]).T
    for atom, _fraction in base:
        values = np.asarray([float(atom.f2(value)) for value in grid])
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            return True  # a vanishing or unusable f2 inside the window is itself an edge-like region
        logs = np.log(values)
        coefficients, *_ = np.linalg.lstsq(design, logs, rcond=None)
        if float(np.max(np.abs(logs - design @ coefficients))) > _EDGE_LOG_RESIDUAL:
            return True
    return False


__all__ = [
    "ENERGY_POLICIES",
    "OpticalConstants",
    "OpticalInputError",
    "OpticalMaterial",
    "TYPED_ENERGY_TOLERANCE_EV",
    "near_absorption_edge",
    "optical_constants",
]
