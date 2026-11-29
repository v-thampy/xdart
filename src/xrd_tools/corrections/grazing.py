"""Grazing-incidence per-pixel corrections (the GI half of the shared stack).

Built on xrayutilities optical constants (xu provides δ/β/n/χ0/αc/absorption_length
but NO ready footprint/Fresnel/solid-angle helpers — those are here).  The hard
invariant (get it wrong and intensity silently corrupts):

  * **footprint, Fresnel/Vineyard, absorption are INTENSITY weights** → they
    multiply into the ``Σnorm`` denominator (same contract as solid-angle /
    polarization: ``I(bin) = Σ raw / Σ norm``).
  * **refraction is a POSITION correction** → it rewrites the per-pixel q (the
    out-of-plane component) and NEVER touches the weight.

αi (incidence) is a per-frame scalar (degrees, from
``Diffractometer.derive_per_frame(...)["incident_angle"]``); αf (exit) is a
per-pixel array (radians) from the GI integrator's exit-angle / qoop map.

All angles are small (grazing), all in **radians** inside the formulas, all
optical constants energy-dependent.  Reference (verified, xrayutilities 1.7.12):
Si @ 10 keV → δ=4.887e-6, β=7.591e-8, αc=0.17913°, absorption_length=129.98 µm.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Mapping

import numpy as np


GI_EXIT_ANGLE_CONVENTION = "xdart_reflection_qoop_v1"
LEGACY_GI_EXIT_ANGLE_CONVENTION = "legacy_xdart_2025_reflection"
_GI_EXIT_ANGLE_CONVENTIONS = frozenset({
    GI_EXIT_ANGLE_CONVENTION,
    LEGACY_GI_EXIT_ANGLE_CONVENTION,
})
# Only values beyond a small multiple of binary64 roundoff are rejected.  This
# is deliberately not a scientific tolerance: a materially impossible ray must
# never be projected back into the physical domain merely to keep a run green.
_ASIN_ROUNDOFF_ATOL = 64.0 * np.finfo(np.float64).eps

#: floor on αf before any 1/sin or transmission (the notebook's grazing guard).
_AF_FLOOR_DEG = 0.01


def validate_gi_exit_angle_convention(value: Any) -> str:
    """Return one supported GI exit-axis identity, refusing unknown meanings."""
    if type(value) is not str or value not in _GI_EXIT_ANGLE_CONVENTIONS:
        raise ValueError(f"unsupported GI exit-angle convention {value!r}")
    return value


def physical_exit_angle_from_qoop(
    q_oop_per_A: np.ndarray | float,
    *,
    incident_angle_rad: np.ndarray | float,
    wavelength_m: float,
) -> np.ndarray:
    """Reconstruct xdart's reflected physical exit angle from q-oop.

    ``q_oop = k0 * (sin(alpha_f) + sin(alpha_i))`` with ``k0`` in inverse
    Angstrom.  The wavelength is the exact integrator/PONI wavelength used to
    produce q-oop; it is intentionally independent of the optical-correction
    energy.  Non-finite inputs and materially impossible asin arguments refuse.
    Only last-bit roundoff at ``+/-1`` is clamped.
    """
    try:
        wavelength = float(wavelength_m)
    except (TypeError, ValueError) as exc:
        raise ValueError("GI exit-angle wavelength must be a positive finite value") from exc
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("GI exit-angle wavelength must be a positive finite value")
    q_oop = np.asarray(q_oop_per_A, dtype=np.float64)
    incidence = np.asarray(incident_angle_rad, dtype=np.float64)
    if not np.all(np.isfinite(q_oop)) or not np.all(np.isfinite(incidence)):
        raise ValueError("GI exit-angle q-oop and incidence must be finite")
    k0_per_A = 2.0 * np.pi / (wavelength * 1.0e10)
    if not np.isfinite(k0_per_A) or k0_per_A <= 0.0:
        raise ValueError("GI exit-angle wavelength gives an invalid wavevector")
    argument = q_oop / k0_per_A - np.sin(incidence)
    outside = (argument < -1.0 - _ASIN_ROUNDOFF_ATOL) | (
        argument > 1.0 + _ASIN_ROUNDOFF_ATOL
    )
    if np.any(outside):
        lo = float(np.min(argument))
        hi = float(np.max(argument))
        raise ValueError(
            "GI exit-angle asin argument is outside the physical domain "
            f"(min={lo:.17g}, max={hi:.17g})"
        )
    return np.arcsin(np.clip(argument, -1.0, 1.0))


def _floor_alpha(alpha_rad: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(alpha_rad, dtype=float), np.radians(_AF_FLOOR_DEG), None)


# ---------------------------------------------------------------------------
# Unambiguous physics primitives (each pinned by a committed gate)
# ---------------------------------------------------------------------------

def fresnel_transmission_sq(alpha_rad: np.ndarray | float, ac_rad: float,
                            beta: float) -> np.ndarray:
    """``|T(α)|²`` — single-interface amplitude transmission (Vineyard factor).

    ``T(α) = 2α / (α + sqrt(α² − αc² + 2iβ))``.  Peaks at ``α = αc`` (the Yoneda
    enhancement); the ``+2iβ`` regularizes the square-root kink so it is smooth
    through αc.
    """
    a = np.asarray(alpha_rad, dtype=float)
    kz_internal = np.sqrt(a * a - ac_rad ** 2 + 2j * beta)
    t = 2.0 * a / (a + kz_internal)
    return np.abs(t) ** 2


def footprint_weight(incident_angle_rad: np.ndarray | float) -> np.ndarray:
    """``1/sin(αi)`` — the over-illumination (illuminated-area) correction factor.

    A per-frame scalar (αi is constant across a frame), so it **cancels in a
    normalized I(q) at fixed αi** and only matters when αi varies frame-to-frame.
    Convention follows the GI-corrections notebook + design doc (``C = 1/sin αi``).
    """
    return 1.0 / np.sin(np.asarray(incident_angle_rad, dtype=float))


def refracted_angle(alpha_rad: np.ndarray | float, ac_rad: float,
                    beta: float) -> np.ndarray:
    """Internal (refracted) angle ``Re(sqrt(α² − αc² + 2iβ))``.

    Always ``< α``; tends to 0 (the evanescent regime) as ``α → αc`` from above
    and below.  Smooth through αc (the complex form, not the real-only clamp).
    """
    a = np.asarray(alpha_rad, dtype=float)
    return np.real(np.sqrt(a * a - ac_rad ** 2 + 2j * beta))


def absorption_path(incident_angle_rad: np.ndarray | float,
                    alpha_f_rad: np.ndarray | float) -> np.ndarray:
    """Geometric path-length sum ``1/sin αi + 1/sin αf`` (thickness-free form A).

    Both angles are floored at 0.01° so a sub-horizon/zero incidence or exit can
    never produce a ``±inf`` or sign-flipped path (1/sin diverges at 0)."""
    return (1.0 / np.sin(_floor_alpha(incident_angle_rad))
            + 1.0 / np.sin(_floor_alpha(alpha_f_rad)))


def film_absorption(incident_angle_rad: np.ndarray | float,
                    alpha_f_rad: np.ndarray | float, mu_per_A: float,
                    thickness_A: float) -> np.ndarray:
    """Finite-film averaged transmission ``A = (1 − e^{−μt·P}) / (μt·P)`` (≤ 1),
    ``P = 1/sin αi + 1/sin αf`` (design / Gasser-2025 form B).  → 1 (thin film) /
    → ``1/(μt·P)`` (thick); the grazing-exit path makes it small at small αf."""
    p = absorption_path(incident_angle_rad, alpha_f_rad)
    x = float(mu_per_A) * float(thickness_A) * p
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(x > 1e-12, (1.0 - np.exp(-x)) / x, 1.0)
    return a


# ---------------------------------------------------------------------------
# The GI correction stack (mode-configured; reads optical constants from xu)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GICorrectionStack:
    """Grazing-incidence per-pixel corrections, configured by material + energy.

    The intensity factors (footprint · Fresnel · absorption) compose into the
    ``Σnorm`` denominator via :meth:`gi_normalization`; refraction rewrites the
    q-map via :meth:`refract_q` (a position correction, never a weight).
    ``None``/off factors are no-ops.

    Composition convention: every intensity factor enters as the per-pixel
    *boost* the measurement carries, so it multiplies into the ``Σnorm``
    denominator of ``I = Σ raw / Σ norm`` and divides back out — footprint
    ``norm·=1/sin αi`` (⇒ ``corrected = raw·sin αi``), Fresnel
    ``norm·=|T(αi)|²|T(αf)|²``, absorption ``norm·=1/P`` (form A) or ``norm·=A``
    (form B).  This matches the GI notebook, textbook GIXS, and the now-unified
    RSM accumulator (``rsm.gridding`` was reconciled onto the same ``Σraw/Σnorm``;
    see docs/design/design_stitch_rsm_accumulator_jun2026.md).  The *absolute* GI
    conventions (``sample_orientation``/tilt) still await a worked GIXSGUI
    real-data cross-check.
    """

    material: str | None = None
    energy_eV: float | None = None
    density_kg_m3: float | None = None        # set → Amorphous; None → predefined Crystal
    film_thickness_A: float | None = None     # None → path-length absorption (form A)
    footprint: bool = True
    refraction: bool = True                   # the POSITION correction
    fresnel: bool = True
    absorption: bool = True

    # -- optical constants from xrayutilities (lazy) ----------------------
    def _material_obj(self):
        import xrayutilities as xu  # noqa: PLC0415
        if not self.material:
            raise ValueError("GICorrectionStack.material is required for GI corrections")
        if self.density_kg_m3 is not None:
            return xu.materials.Amorphous(self.material, float(self.density_kg_m3))
        try:
            return getattr(xu.materials, self.material)
        except AttributeError as exc:
            raise ValueError(
                f"{self.material!r} is not a predefined xrayutilities material; "
                "pass density_kg_m3= to build an Amorphous material instead"
            ) from exc

    def optical_constants(self) -> dict[str, float]:
        """``{αc_rad, beta, k0_per_A, mu_per_A, delta}`` at this material+energy."""
        import xrayutilities as xu  # noqa: PLC0415
        if self.energy_eV is None:
            raise ValueError("GICorrectionStack.energy_eV is required")
        mat = self._material_obj()
        en = float(self.energy_eV)
        lam_A = float(xu.utilities.en2lam(en))
        absL_A = float(mat.absorption_length(en)) * 1.0e4  # µm → Å
        return {
            "ac_rad": float(mat.critical_angle(en, deg=False)),
            "beta": float(mat.ibeta(en)),
            "delta": float(mat.delta(en)),
            "k0_per_A": 2.0 * np.pi / lam_A,
            "mu_per_A": 1.0 / absL_A,
        }

    # -- the shared model (GI-CORRECTIONS-1222: one model for Int, Stitch and RSM) --
    def to_spec(self) -> "GICorrections":
        """This historical stack as the shared spec: a predefined crystal (no density), a formula with a density,
        the thickness, and its decoded flags (the footprint becomes the unbounded model)."""
        from xrd_tools.corrections.optics import OpticalMaterial  # noqa: PLC0415
        if not self.material:
            raise ValueError("GICorrectionStack.material is required for GI corrections")
        film = (OpticalMaterial(formula=self.material, density_g_cm3=float(self.density_kg_m3) / 1000.0)
                if self.density_kg_m3 is not None else OpticalMaterial(crystal=self.material))
        thickness = None if self.film_thickness_A is None else float(self.film_thickness_A) * 1.0e-10
        return GICorrections(film=film, film_thickness_m=thickness,
                             footprint=Footprint("unbounded" if self.footprint else "off"),
                             fresnel=bool(self.fresnel), absorption=bool(self.absorption),
                             refraction=bool(self.refraction))

    def optical_constants_at(self, energy_eV: float):
        """The film's optical constants at ``energy_eV`` through the shared optics owner."""
        from xrd_tools.corrections.optics import optical_constants  # noqa: PLC0415
        return optical_constants(self.to_spec().film, float(energy_eV))

    # -- INTENSITY factors → the Σnorm denominator ------------------------
    def gi_normalization(self, *, incident_angle_deg: float,
                         alpha_f_rad: np.ndarray) -> np.ndarray:
        """Per-pixel GI intensity normalization: the shared model's footprint × G.

        ``incident_angle_deg`` and ``alpha_f_rad`` are physical angles to the sample surface. Multiply this into
        the base (solid-angle·polarization) normalization; the accumulator forms ``I = Σ raw / Σ norm``. With an
        optical factor, pixels at or below the horizon (exit angle <= 0) are NaN: left out, never floored (the
        Stitch and RSM accumulators drop non-finite weights). Refraction is NOT here.
        """
        if self.energy_eV is None:
            raise ValueError("GICorrectionStack.energy_eV is required")
        spec = self.to_spec()
        incidence = float(np.radians(float(incident_angle_deg)))
        af = np.asarray(alpha_f_rad, dtype=float)
        norm = np.full(np.shape(af), spec.footprint.factor(incidence) if spec.footprint.model != "off" else 1.0)
        if spec.optical:
            film = self.optical_constants_at(self.energy_eV)
            eligible = (af > 0.0) & (af < np.pi / 2.0)
            factor = np.full(np.shape(af), np.nan)
            if np.any(eligible):
                factor[eligible] = film_field_factor(incidence, af[eligible], film=film,
                                                     thickness_m=spec.film_thickness_m,
                                                     fresnel=spec.fresnel, absorption=spec.absorption)
            norm = norm * factor
        return norm

    # -- POSITION correction → the q-map ----------------------------------
    def refract_q(self, *, incident_angle_deg: float, alpha_f_rad: np.ndarray,
                  q_total: np.ndarray, q_z: np.ndarray) -> np.ndarray:
        """Refraction-shifted ``|q|``: replace the out-of-plane component with the
        refracted ``qz`` (Snell), keeping the in-plane part.  Maps measured qz
        **down** (peaks shift to smaller qz); the shift vanishes far above αc.

        Contract: reflection-geometry GI — every pixel is taken to be in the
        **upper (qz ≥ 0) half-plane**.  The sign of the input ``q_z`` is not used
        (only ``q_total² − q_z²`` enters, recovering the in-plane magnitude), and
        the returned ``|q|`` is always built from a non-negative refracted ``qz``.
        A genuinely below-horizon pixel would be folded to ``+qz`` — do not feed
        transmission-geometry (qz < 0) pixels here."""
        oc = self.optical_constants()
        k0 = oc["k0_per_A"]
        ai_in = refracted_angle(np.radians(float(incident_angle_deg)),
                                oc["ac_rad"], oc["beta"])
        af_in = refracted_angle(_floor_alpha(alpha_f_rad), oc["ac_rad"], oc["beta"])
        qz_refr = k0 * (np.sin(af_in) + np.sin(ai_in))
        q_ip2 = np.asarray(q_total, dtype=float) ** 2 - np.asarray(q_z, dtype=float) ** 2
        return np.sqrt(np.clip(q_ip2 + qz_refr ** 2, 0.0, None))

    # -- provenance -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "material": self.material, "energy_eV": self.energy_eV,
            "density_kg_m3": self.density_kg_m3,
            "film_thickness_A": self.film_thickness_A,
            "footprint": self.footprint, "refraction": self.refraction,
            "fresnel": self.fresnel, "absorption": self.absorption,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GICorrectionStack":
        return cls(
            material=d.get("material"), energy_eV=d.get("energy_eV"),
            density_kg_m3=d.get("density_kg_m3"),
            film_thickness_A=d.get("film_thickness_A"),
            footprint=bool(d.get("footprint", True)),
            refraction=bool(d.get("refraction", True)),
            fresnel=bool(d.get("fresnel", True)),
            absorption=bool(d.get("absorption", True)),
        )


@dataclass(frozen=True)
class GISettings:
    """Grazing-incidence settings shared by ``StitchPlan`` + ``RSMPlan``.

    Bundles the per-pixel GI :class:`GICorrectionStack` (footprint / Fresnel /
    absorption / refraction) with the pyFAI fiber **sample geometry** — so the
    GUI's "measurement config" panel binds to ONE object instead of four loose
    plan fields, and Stitch and RSM share one GI contract.

    ``incident_angle_deg`` is a FIXED αi; ``None`` means "derive per-frame from
    the Diffractometer's incident_angle mapping" (Stitch supports per-frame αi;
    RSM is fixed-αi only for now).  ``sample_orientation``/``tilt_deg`` are the
    pyFAI fiber EXIF orientation + roll.

    (The reduction-side :class:`~xrd_tools.reduction.GIMode` stays separate — it
    carries reduction-output baggage, ``mode_1d/2d``/``method``/``npt_oop``; a
    future convergence is noted but not in scope.)
    """

    corrections: "GICorrectionStack | None" = None
    incident_angle_deg: float | None = None
    sample_orientation: int = 1
    tilt_deg: float = 0.0
    gi_exit_angle_convention: str = GI_EXIT_ANGLE_CONVENTION
    integrator_wavelength_m: float | None = None

    def __post_init__(self) -> None:
        validate_gi_exit_angle_convention(self.gi_exit_angle_convention)
        if self.integrator_wavelength_m is not None:
            wavelength = float(self.integrator_wavelength_m)
            if not np.isfinite(wavelength) or wavelength <= 0.0:
                raise ValueError("GISettings.integrator_wavelength_m must be positive and finite")
            object.__setattr__(self, "integrator_wavelength_m", wavelength)

    def to_dict(self) -> dict[str, Any]:
        return {
            "corrections": (self.corrections.to_dict()
                            if self.corrections is not None else None),
            "incident_angle_deg": self.incident_angle_deg,
            "sample_orientation": self.sample_orientation,
            "tilt_deg": self.tilt_deg,
            "gi_exit_angle_convention": self.gi_exit_angle_convention,
            "integrator_wavelength_m": self.integrator_wavelength_m,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GISettings":
        data = dict(d)
        legacy_keys = {
            "corrections", "incident_angle_deg", "sample_orientation", "tilt_deg",
        }
        current_keys = legacy_keys | {
            "gi_exit_angle_convention", "integrator_wavelength_m",
        }
        keys = set(data)
        if keys == legacy_keys:
            convention = LEGACY_GI_EXIT_ANGLE_CONVENTION
            wavelength = None
        elif keys == current_keys:
            convention = validate_gi_exit_angle_convention(
                data["gi_exit_angle_convention"]
            )
            wavelength = data["integrator_wavelength_m"]
        else:
            raise ValueError("GI settings have an unsupported keyset")
        c = data.get("corrections")
        return cls(
            corrections=(GICorrectionStack.from_dict(c) if c is not None else None),
            incident_angle_deg=data.get("incident_angle_deg"),
            sample_orientation=int(data.get("sample_orientation", 1)),
            tilt_deg=float(data.get("tilt_deg", 0.0)),
            gi_exit_angle_convention=convention,
            integrator_wavelength_m=wavelength,
        )


# ---------------------------------------------------------------------------
# GI-CORRECTIONS-1222: the tilted pose, depth and the field in a film on a substrate
# ---------------------------------------------------------------------------
#
# The fiber pose (theta, tilt) is pyFAI's: pitch theta, then roll tilt. In pyFAI's (beam, horizontal,
# vertical) basis, after its transverse sample-orientation map, the sample normal is
# n = (-sin theta cos t, -sin t, cos theta cos t). Every correction uses the PHYSICAL angles to that normal:
# incidence asin(sin theta cos t) and exit asin(k_out . n) = asin(q_oop / k0 - sin theta cos t). At zero tilt
# they equal the established exit-angle display axis (``physical_exit_angle_from_qoop``), which keeps its
# convention (ledger GI-EXIT-ANGLE-TILT).
#
# A medium of index n = 1 - delta + i beta has q(alpha) = sqrt(sin^2 alpha - 2 delta + 2 i beta) on the passive
# branch (Im q >= 0, Re q >= 0), so kz = k0 q. The film (thickness t) sits on an optional substrate; the field
# in the film is anchored at the lower interface, E(z) = A [exp(i k z) + r12 exp(i k (2t - z))].

#: Below this |k0 q1 t| a leg is taken at its lossless critical limit (the field is linear in depth there);
#: the difference from the exact field is O((k0 q1 t)^2) < 1e-8.
_CRITICAL_KT = 1.0e-4
#: Above this |Im(k0 q1) t| the trigonometric field form would overflow; the exponential form is used.
_THICK_IM_KT = 30.0


def _optics_error(message: str) -> Exception:
    from xrd_tools.corrections.optics import OpticalInputError  # noqa: PLC0415
    return OpticalInputError(message)


def _admitted_angles(alpha_rad: np.ndarray | float, name: str) -> np.ndarray:
    alpha = np.asarray(alpha_rad, dtype=np.float64)
    if alpha.size == 0 or not np.all(np.isfinite(alpha)) or np.any(alpha <= 0.0) or np.any(alpha >= np.pi / 2.0):
        raise _optics_error(f"the {name} must lie strictly between 0 and 90 degrees")
    return alpha


def _thickness(thickness_m: Any) -> float | None:
    if thickness_m is None:
        return None
    if isinstance(thickness_m, bool) or not isinstance(thickness_m, (int, float, np.floating, np.integer)):
        raise _optics_error("the film thickness must be a positive finite length")
    value = float(thickness_m)
    if not np.isfinite(value) or value <= 0.0:
        raise _optics_error("the film thickness must be a positive finite length")
    return value


def _same_energy(film: Any, substrate: Any) -> None:
    if substrate is not None and not np.isclose(film.energy_eV, substrate.energy_eV, rtol=1e-12, atol=0.0):
        raise _optics_error("the film and substrate optical constants must be at the same energy")


def sample_normal(theta_rad: float, tilt_rad: float) -> np.ndarray:
    """The sample normal of the fiber pose in pyFAI's (beam, horizontal, vertical) basis."""
    theta, tilt = float(theta_rad), float(tilt_rad)
    return np.array((-np.sin(theta) * np.cos(tilt), -np.sin(tilt), np.cos(theta) * np.cos(tilt)))


#: The refracted coordinates (DESIGN §3.5), as the record states them.
GI_REFRACTION_CONVENTION = (
    "transmitted-transmitted: q_oop' = q_oop + k0 [Re q1(ai) - sin ai + Re q1(af) - sin af], "
    "q1(a) = sqrt(sin^2 a - 2 delta + 2i beta) of the film, k0 from the frame's mapping wavelength, physical angles; "
    "q_ip kept; |q|' and chi_GI' from q_ip and q_oop'; only pixels above the horizon")


def refracted_normal_sine(s: np.ndarray | float, delta: float, beta: float) -> np.ndarray:
    """Re q1 for sin(alpha) = s in a film of index 1 - delta + i beta: the real part of the passive root
    sqrt(s^2 - 2 delta + 2i beta) (the field core's q), in real arithmetic. With a = s^2 - 2 delta and b = 2 beta it is
    sqrt((|a + ib| + a) / 2), or b / sqrt(2 (|a + ib| - a)) when a < 0 (no cancellation); for delta = beta = 0 and
    s >= 0 it returns s exactly. It is below s exactly when beta^2 < 2 delta s^2."""
    s = np.asarray(s, dtype=np.float64)
    a = s * s - 2.0 * float(delta)
    b = 2.0 * float(beta)
    h = np.hypot(a, b)
    out = np.sqrt((h + a) * 0.5)
    below = a < 0.0
    if np.any(below):
        out = np.where(below, b / np.sqrt(2.0 * np.where(below, h - a, 1.0)), out)
    return out


def physical_incidence(theta_rad: float, tilt_rad: float) -> float:
    """The physical incidence asin(sin theta cos tilt) of a fiber pose (theta and tilt in radians)."""
    return float(np.arcsin(np.sin(float(theta_rad)) * np.cos(float(tilt_rad))))


def physical_exit_from_qoop(
    q_oop_per_A: np.ndarray | float,
    *,
    theta_rad: float,
    tilt_rad: float,
    wavelength_m: float,
) -> np.ndarray:
    """The physical exit angle asin(q_oop / k0 - sin theta cos tilt) for pyFAI's q_oop (inverse Angstrom).

    ``wavelength_m`` is the frame integrator's (mapping) wavelength. Non-finite inputs and materially
    impossible arcsine arguments refuse; only last-bit roundoff at +/-1 is clamped.
    """
    wavelength = float(wavelength_m)
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("GI exit-angle wavelength must be a positive finite value")
    q_oop = np.asarray(q_oop_per_A, dtype=np.float64)
    if not np.all(np.isfinite(q_oop)) or not np.isfinite(theta_rad) or not np.isfinite(tilt_rad):
        raise ValueError("GI exit-angle q-oop, incidence and tilt must be finite")
    k0_per_A = 2.0 * np.pi / (wavelength * 1.0e10)
    argument = q_oop / k0_per_A - np.sin(float(theta_rad)) * np.cos(float(tilt_rad))
    if np.any((argument < -1.0 - _ASIN_ROUNDOFF_ATOL) | (argument > 1.0 + _ASIN_ROUNDOFF_ATOL)):
        raise ValueError("GI exit-angle asin argument is outside the physical domain")
    return np.arcsin(np.clip(argument, -1.0, 1.0))


def passive_q(alpha_rad: np.ndarray | float, delta: float, beta: float) -> np.ndarray:
    """q = sqrt(sin^2 alpha - 2 delta + 2 i beta) on the passive branch (Im q >= 0, Re q >= 0)."""
    s = np.sin(np.asarray(alpha_rad, dtype=np.float64))
    q = np.sqrt((s * s - 2.0 * float(delta)) + 2j * float(beta))
    flip = (q.imag < 0.0) | ((q.imag == 0.0) & (q.real < 0.0))
    return np.where(flip, -q, q)


def fresnel_transmission(alpha_rad: np.ndarray | float, constants: Any) -> np.ndarray:
    """The air-to-film amplitude transmission 2 sin alpha / (sin alpha + q) (exact, not small-angle)."""
    alpha = _admitted_angles(alpha_rad, "angle")
    s = np.sin(alpha)
    return 2.0 * s / (s + passive_q(alpha, constants.delta, constants.beta))


def penetration_depth_1e(alpha_rad: np.ndarray | float, constants: Any) -> np.ndarray | float:
    """The 1/e intensity depth of the transmitted beam along the normal, 1 / (2 k0 Im q), in metres.

    Single interface, film material. A lossless propagating leg (Im q = 0) gives infinity: unbounded in this
    model. Near and below the critical angle the value is a model-dependent estimate.
    """
    alpha = _admitted_angles(alpha_rad, "angle")
    damping = 2.0 * constants.k0_per_m * passive_q(alpha, constants.delta, constants.beta).imag
    with np.errstate(divide="ignore"):
        depth = np.where(damping > 0.0, 1.0 / damping, np.inf)
    return float(depth) if np.ndim(depth) == 0 else depth


def scattering_depth(alpha_i_rad: np.ndarray | float, alpha_f_rad: np.ndarray | float, constants: Any):
    """The 1/e depth of the scattered intensity, 1 / (2 k0 (Im q_i + Im q_f)), in metres (infinite if lossless)."""
    ai = _admitted_angles(alpha_i_rad, "incidence")
    af = _admitted_angles(alpha_f_rad, "exit angle")
    damping = 2.0 * constants.k0_per_m * (passive_q(ai, constants.delta, constants.beta).imag
                                          + passive_q(af, constants.delta, constants.beta).imag)
    with np.errstate(divide="ignore"):
        depth = np.where(damping > 0.0, 1.0 / damping, np.inf)
    return float(depth) if np.ndim(depth) == 0 else depth


def _leg(alpha: np.ndarray, film: Any, thickness: float, substrate: Any) -> dict[str, np.ndarray]:
    k0 = film.k0_per_m
    q0 = np.sin(alpha).astype(np.complex128)
    q1 = passive_q(alpha, film.delta, film.beta)
    q2 = passive_q(alpha, substrate.delta, substrate.beta)
    return {"k0": k0, "q0": q0, "q1": q1, "q2": q2, "kappa": k0 * q1}


def film_field(z_m: np.ndarray | float, alpha_rad: float, film: Any, thickness_m: float, substrate: Any) -> np.ndarray:
    """The complex field E(z) in the film (unit incident amplitude), z in metres down from the surface.

    Stable for every q1: the trigonometric form 2 q0 [cos(k w) + i k0 q2 S(w)] / [(q0 + q2) cos(k t) -
    i k0 (q0 q2 + q1^2) S(t)], w = z - t, S(x) = sin(k x) / k, which is finite at lossless critical incidence
    (it becomes 2 q0 [1 - i k0 q2 (t - z)] / [q0 + q2 - i k0 q0 q2 t]); the exponential form, anchored at the
    lower interface, for thick absorbing films. ``substrate`` None means index-matched below the film.
    """
    t = _thickness(thickness_m)
    alpha = _admitted_angles(alpha_rad, "angle")
    if alpha.ndim != 0:
        raise ValueError("film_field takes one angle")
    _same_energy(film, substrate)
    leg = _leg(alpha, film, t, substrate if substrate is not None else film)
    z = np.asarray(z_m, dtype=np.float64)
    q0, q1, q2, kappa, k0 = leg["q0"], leg["q1"], leg["q2"], leg["kappa"], leg["k0"]
    if abs(kappa.imag) * t > _THICK_IM_KT:
        r01 = (q0 - q1) / (q0 + q1)
        t01 = 2.0 * q0 / (q0 + q1)
        r12 = (q1 - q2) / (q1 + q2)
        amplitude = t01 / (1.0 + r01 * r12 * np.exp(2j * kappa * t))
        return amplitude * (np.exp(1j * kappa * z) + r12 * np.exp(1j * kappa * (2.0 * t - z)))
    w = z - t

    def s_of(x):  # sin(kappa x) / kappa, exact x at kappa = 0
        return x * np.sinc(kappa * x / np.pi)

    numerator = np.cos(kappa * w) + 1j * k0 * q2 * s_of(w)
    denominator = (q0 + q2) * np.cos(kappa * t) - 1j * k0 * (q0 * q2 + q1 * q1) * s_of(t)
    return 2.0 * q0 * numerator / denominator


def film_reflectivity(alpha_rad: np.ndarray | float, film: Any, thickness_m: float, substrate: Any) -> np.ndarray:
    """The specular reflectivity |R|^2 of the film on the substrate (R = E(0) - 1, stable at critical)."""
    alpha = _admitted_angles(alpha_rad, "angle")
    values = [abs(film_field(np.array([0.0]), float(a), film, thickness_m, substrate)[0] - 1.0) ** 2
              for a in np.ravel(alpha)]
    out = np.asarray(values, dtype=np.float64).reshape(alpha.shape)
    return float(out) if out.ndim == 0 else out


def _phi(x: np.ndarray) -> np.ndarray:
    """expm1(x) / x with its limit 1 at x = 0 (complex-safe; for Re x <= 0 or moderate x)."""
    x = np.asarray(x, dtype=np.complex128)
    small = np.abs(x) < 1.0e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + x / 2.0, np.expm1(safe) / safe)


def _exp_integral(mu: np.ndarray, lam: np.ndarray, t: float) -> np.ndarray:
    """The integral over [0, t] of exp(mu + lam z), anchored at its non-growing endpoint.

    For Re lam <= 0 it is exp(mu) t phi(lam t); otherwise exp(mu + lam t) t phi(-lam t), so no branch ever
    exponentiates a growing argument.
    """
    mu, lam = np.broadcast_arrays(np.asarray(mu, dtype=np.complex128), np.asarray(lam, dtype=np.complex128))
    out = np.empty(mu.shape, dtype=np.complex128)
    growing = lam.real > 0.0
    keep = ~growing
    out[keep] = np.exp(mu[keep]) * t * _phi(lam[keep] * t)
    out[growing] = np.exp(mu[growing] + lam[growing] * t) * t * _phi(-lam[growing] * t)
    return out


def _leg_terms(leg: dict[str, np.ndarray], t: float) -> tuple[np.ndarray, list[tuple]]:
    """|E(z)|^2 of a regular leg as |A|^2 * sum_k c_k exp(mu_k + lam_k z)."""
    q0, q1, q2, kappa = leg["q0"], leg["q1"], leg["q2"], leg["kappa"]
    r01 = (q0 - q1) / (q0 + q1)
    t01 = 2.0 * q0 / (q0 + q1)
    r12 = (q1 - q2) / (q1 + q2)
    amplitude = np.abs(t01 / (1.0 + r01 * r12 * np.exp(2j * kappa * t))) ** 2
    a, b = kappa.real, kappa.imag
    ones = np.ones_like(r12)
    terms = [
        (ones, np.zeros_like(r12), -2.0 * b + 0j),
        (np.abs(r12) ** 2 + 0j, -4.0 * b * t + 0j, 2.0 * b + 0j),
        (r12, -2.0 * b * t + 2j * a * t, -2j * a),
        (np.conj(r12), -2.0 * b * t - 2j * a * t, 2j * a),
    ]
    return amplitude, terms


#: Below |lambda t| = 0.5 the product form (e^x - 1) / lambda loses digits; there the anchored expm1 form decides.
_PRODUCT_FORM_MIN_KT = 0.5
#: Beyond e^300 a separate exponential factor could under- or overflow (a thick film): the anchored form decides.
_PRODUCT_FORM_MAX_EXP = 300.0


def _phi_real(x: np.ndarray) -> np.ndarray:
    """expm1(x) / x for real x, with its limit 1 at x = 0."""
    small = np.abs(x) < 1.0e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + x / 2.0, np.expm1(safe) / safe)


def _real_exp_integral(mu: np.ndarray, lam: np.ndarray, t: float) -> np.ndarray:
    """The integral over [0, t] of exp(mu + lam z) for real mu and lam, anchored as ``_exp_integral``."""
    growing = lam > 0.0
    x = np.where(growing, -lam, lam) * t
    shift = np.where(growing, lam * t, 0.0)
    return np.exp(mu + shift) * t * _phi_real(x)


class _ExpTerm:
    """One term c exp(mu + lam z) of a leg's |E(z)|^2, with exp(mu) and exp(lam t) evaluated once."""

    __slots__ = ("c", "mu", "lam", "e_mu", "e_lam", "bounded")

    @classmethod
    def of(cls, c, mu, lam, t: float) -> "_ExpTerm":
        term = cls()
        term.c, term.mu, term.lam = c, mu, lam
        with np.errstate(over="ignore", under="ignore"):
            term.e_mu, term.e_lam = np.exp(mu), np.exp(lam * t)
        term.bounded = ((np.abs(np.real(mu)) <= _PRODUCT_FORM_MAX_EXP)
                        & (np.abs(np.real(lam)) * t <= _PRODUCT_FORM_MAX_EXP))
        return term

    def conj(self) -> "_ExpTerm":
        term = _ExpTerm()
        term.c, term.mu, term.lam = np.conj(self.c), np.conj(self.mu), np.conj(self.lam)
        term.e_mu, term.e_lam, term.bounded = np.conj(self.e_mu), np.conj(self.e_lam), self.bounded
        return term


def _pair_integral(a: _ExpTerm, b: _ExpTerm, t: float) -> np.ndarray:
    """c_a c_b times the integral over [0, t] of exp(mu_a + mu_b + (lam_a + lam_b) z).

    The product form exp(mu_a) exp(mu_b) (exp(lam_a t) exp(lam_b t) - 1) / lam needs no transcendental per pair;
    where |lam t| is small or a separate factor is unbounded, the anchored expm1 form gives the value instead.
    """
    lam = a.lam + b.lam
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = a.e_mu * b.e_mu * (a.e_lam * b.e_lam - 1.0) / lam
    unsafe = (np.abs(lam) * t < _PRODUCT_FORM_MIN_KT) | ~(a.bounded & b.bounded)
    if np.any(unsafe):
        shape = np.broadcast(value, unsafe).shape
        value = np.array(np.broadcast_to(value, shape), dtype=np.complex128)
        where = np.nonzero(np.broadcast_to(unsafe, shape))
        value[where] = _exp_integral(np.broadcast_to(a.mu + b.mu, shape)[where],
                                     np.broadcast_to(lam, shape)[where], t)
    return a.c * b.c * value


def _leg_parts(leg: dict[str, np.ndarray], t: float):
    """A regular leg's |E(z)|^2 = A [e^{-2bz} + |r|^2 e^{-4bt+2bz} + 2 Re(r e^{-2bt+2iat} e^{-2iaz})]: A, its two
    real terms and its complex term (the conjugate is implied), each as (c, mu, lam)."""
    q0, q1, q2, kappa = leg["q0"], leg["q1"], leg["q2"], leg["kappa"]
    r01 = (q0 - q1) / (q0 + q1)
    t01 = 2.0 * q0 / (q0 + q1)
    r12 = (q1 - q2) / (q1 + q2)
    amplitude = np.abs(t01 / (1.0 + r01 * r12 * np.exp(2j * kappa * t))) ** 2
    a, b = kappa.real, kappa.imag
    real = ((np.ones_like(b), np.zeros_like(b), -2.0 * b), (np.abs(r12) ** 2, -4.0 * b * t, 2.0 * b))
    return amplitude, real, (r12, -2.0 * b * t + 2j * a * t, -2j * a)


def _regular_field_sum(leg_i: dict[str, np.ndarray], leg_f: dict[str, np.ndarray], t: float) -> np.ndarray:
    """The integral over the film of |E_i(z)|^2 |E_f(z)|^2 for regular legs (metres), exact.

    The 4 x 4 term products pair into conjugates: 4 real integrals and 6 complex ones, twice their real part. A
    per-frame incidence leg is one value, broadcast against the exit pixels.
    """
    amp_i, real_i, cplx_i = _leg_parts(leg_i, t)
    amp_f, real_f, cplx_f = _leg_parts(leg_f, t)
    total = 0.0
    for c_i, mu_i, lam_i in real_i:
        for c_f, mu_f, lam_f in real_f:
            total = total + c_i * c_f * _real_exp_integral(mu_i + mu_f, lam_i + lam_f, t)
    terms_i = [_ExpTerm.of(c + 0j, mu + 0j, lam + 0j, t) for c, mu, lam in real_i]
    terms_f = [_ExpTerm.of(c + 0j, mu + 0j, lam + 0j, t) for c, mu, lam in real_f]
    wave_i, wave_f = _ExpTerm.of(*cplx_i, t), _ExpTerm.of(*cplx_f, t)
    acc = _pair_integral(wave_i, wave_f, t) + _pair_integral(wave_i, wave_f.conj(), t)
    for term in terms_i:
        acc = acc + _pair_integral(term, wave_f, t)
    for term in terms_f:
        acc = acc + _pair_integral(wave_i, term, t)
    return amp_i * amp_f * (total + 2.0 * acc.real)


def _critical_polynomial(leg: dict[str, np.ndarray], t: float) -> tuple[float, np.ndarray]:
    """|E(z)|^2 of a lossless critical leg as |C|^2 * (p0 + p1 z + p2 z^2)."""
    q0, q2, k0 = complex(leg["q0"]), complex(leg["q2"]), leg["k0"]
    gamma = k0 * q2
    scale = abs(2.0 * q0 / (q0 + q2 - 1j * k0 * q0 * q2 * t)) ** 2
    g_i, g2 = gamma.imag, abs(gamma) ** 2
    # |1 - i gamma (t - z)|^2 = 1 + 2 g_i w + |gamma|^2 w^2, w = t - z
    p0 = 1.0 + 2.0 * g_i * t + g2 * t * t
    p1 = -2.0 * g_i - 2.0 * g2 * t
    p2 = g2
    return scale, np.array([p0, p1, p2])


def _moment(n: int, mu: complex, lam: complex, t: float) -> complex:
    """The integral over [0, t] of z^n exp(mu + lam z), stable for every lam (n <= 4)."""
    from math import comb, factorial  # noqa: PLC0415

    def decaying(power: int, rate: complex) -> complex:  # integral of z^power exp(rate z), Re rate <= 0
        x = rate * t
        if abs(x) <= 8.0:
            return t ** (power + 1) * sum(x ** m / (factorial(m) * (power + m + 1)) for m in range(80))
        value = np.expm1(x) / rate
        for k in range(1, power + 1):
            value = (t ** k * np.exp(x) - k * value) / rate
        return value

    if lam.real <= 0.0:
        return np.exp(mu) * decaying(n, lam)
    total = sum(comb(n, k) * t ** (n - k) * (-1) ** k * decaying(k, -lam) for k in range(n + 1))
    return np.exp(mu + lam * t) * total


def film_field_factor(
    alpha_i_rad: np.ndarray | float,
    alpha_f_rad: np.ndarray | float,
    *,
    film: Any,
    thickness_m: float | None = None,
    substrate: Any = None,
    fresnel: bool = True,
    absorption: bool = True,
) -> np.ndarray | float:
    """The optical factor G for physical incidence and exit angles (radians), per pixel.

    Joint Fresnel/absorption and absorption-only factors are in nanometres (the depth-integrated field
    intensity product); Fresnel-only is dimensionless. Without a substrate the factors separate: Fresnel
    |T(ai)|^2 |T(af)|^2, absorption Lambda (thick) or Lambda (1 - exp(-t / Lambda)) (finite). With a substrate
    (which needs a thickness) the two are one linked calculation of the integral over the film of
    |E(z; ai)|^2 |E(z; af)|^2. A semi-infinite film with zero total damping diverges and refuses.
    """
    incidence = _admitted_angles(alpha_i_rad, "incidence")
    af = _admitted_angles(alpha_f_rad, "exit angle")
    one_incidence = incidence.ndim == 0  # a frame's call: one incidence for every exit pixel
    ai, af = np.broadcast_arrays(incidence, af)
    scalar = ai.ndim == 0
    ai, af = np.atleast_1d(ai), np.atleast_1d(af)
    t = _thickness(thickness_m)
    if substrate is not None and t is None:
        raise _optics_error("a substrate needs a film thickness")
    if substrate is not None and not (fresnel and absorption):
        raise _optics_error("with a substrate, Fresnel transmission and absorption are one linked calculation")
    _same_energy(film, substrate)
    if not (fresnel or absorption):
        out = np.ones(ai.shape, dtype=np.float64)
        return float(out[0]) if scalar else out
    if substrate is None:
        factor = np.ones(ai.shape, dtype=np.float64)
        if fresnel:
            factor = factor * (np.abs(fresnel_transmission(ai, film)) ** 2 * np.abs(fresnel_transmission(af, film)) ** 2)
        if absorption:
            damping = 2.0 * film.k0_per_m * (passive_q(ai, film.delta, film.beta).imag
                                             + passive_q(af, film.delta, film.beta).imag)
            if t is None:
                if np.any(damping <= 0.0):
                    raise _optics_error("a semi-infinite film without absorption makes the depth integral diverge; "
                                        "give a thickness or a nonzero beta")
                factor = factor * (1.0e9 / damping)
            else:
                factor = factor * (1.0e9 * t * np.real(_phi(-damping * t)))
        return float(factor[0]) if scalar else factor
    legs_i = _leg(np.atleast_1d(incidence) if one_incidence else ai, film, t, substrate)
    legs_f = _leg(af, film, t, substrate)
    critical_i = np.abs(legs_i["kappa"]) * t < _CRITICAL_KT
    critical_f = np.abs(legs_f["kappa"]) * t < _CRITICAL_KT
    regular = ~(critical_i | critical_f)
    total = np.zeros(ai.shape, dtype=np.float64)

    def at(legs, where):
        return {k: (v[where] if isinstance(v, np.ndarray) else v) for k, v in legs.items()}
    if np.any(regular):
        total[regular] = _regular_field_sum(legs_i if one_incidence else at(legs_i, regular), at(legs_f, regular), t)
    for index in zip(*np.nonzero(~regular)):
        own = (0,) if one_incidence else index
        total[index] = _mixed_critical_integral(at(legs_i, own), at(legs_f, index), bool(critical_i[own]),
                                                bool(critical_f[index]), t)
    out = total * 1.0e9
    return float(out[0]) if scalar else out


def _mixed_critical_integral(leg_i: dict, leg_f: dict, crit_i: bool, crit_f: bool, t: float) -> float:
    if crit_i and crit_f:
        s_i, p_i = _critical_polynomial(leg_i, t)
        s_f, p_f = _critical_polynomial(leg_f, t)
        product = np.convolve(p_i, p_f)
        return float(s_i * s_f * sum(c * t ** (n + 1) / (n + 1) for n, c in enumerate(product)))
    critical, regular = (leg_i, leg_f) if crit_i else (leg_f, leg_i)
    scale, poly = _critical_polynomial(critical, t)
    reg = {k: np.asarray(v) for k, v in regular.items()}
    amplitude, terms = _leg_terms(reg, t)
    acc = 0.0 + 0.0j
    for c, mu, lam in terms:
        for n, p in enumerate(poly):
            acc += complex(c) * p * _moment(n, complex(mu), complex(lam), t)
    return float(scale * float(amplitude) * acc.real)


# ---------------------------------------------------------------------------
# GI-CORRECTIONS-1222 stage 2: the shared correction spec and a frame's terms
# ---------------------------------------------------------------------------
#
# One immutable spec, GICorrections, holds the film (and optional substrate) optics, the footprint model and the
# factor toggles. A frame's terms are built once per frame geometry: the physical incidence from the pose, the
# footprint factor f (a per-frame scalar that multiplies the producer normalization), the optical factor G per
# pixel (it multiplies the flat inside the normalization denominator) and the geometric horizon mask (pixels at or
# below the sample surface, left out whenever G is applied). Refraction (stage 4) changes coordinates only.

GI_CORRECTIONS_SCHEMA = "xdart.gi-corrections"
GI_CORRECTIONS_VERSION = 1
#: The field model of every optical factor written by this version.
GI_FIELD_MODEL = "xdart_gi_film_field_v1"
FOOTPRINT_MODELS = ("off", "unbounded", "finite")
BEAM_PROFILES = ("top_hat", "gaussian")
#: The depth criterion the record and the guide state with every depth value.
GI_DEPTH_CRITERION = ("1/e intensity depth of the transmitted beam along the surface normal, single interface, "
                      "film material; near and below the critical angle a model-dependent estimate")
#: Pixels at or below the sample surface carry no transmission into the film and are left out (never floored).
GI_HORIZON_POLICY = "exit angle <= 0 excluded wherever an optical factor applies"


class _BuildCounter:
    """How many frame-terms builds each provider role made (a diagnostic the cache tests read)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    def add(self, role: str) -> None:
        with self._lock:
            self._counts[role] = self._counts.get(role, 0) + 1

    def count(self, role: str = "fiber") -> int:
        with self._lock:
            return self._counts.get(role, 0)

    @property
    def value(self) -> int:
        return self.count("fiber")


GI_TERMS_BUILDS = _BuildCounter()
#: How many exit pixels one block of a frame's field evaluation takes (its transients stay near 0.2 GiB).
_TERMS_BLOCK_PIXELS = 1 << 18
# The per-worker memory of one terms build and what a worker then holds, measured at a pose the integrator had not
# seen on three detectors (1.0, 4.5 and 9.4 Mpixel; probes/s2b3/terms_memory_v2.py, v3): the exit-angle phase holds
# pyFAI's float64 q_oop with the exit angles and their temporaries (32.004 B per pixel at 9.4 Mpixel, funded at 36 so a
# small temporary cannot pass it); the field phase the exit angles, horizon
# and G (13 B per pixel) and one block's transients (about 600 B per evaluated pixel with a substrate, 100 B without;
# rounded up here); between builds the held entry (horizon and G) and the composed flat with its faults hold 14 B per
# pixel with a float64 user flat. A build drops the previous entry first, so the peak is the larger phase. pyFAI's own
# pose read is serialised by the cold-geometry lock, and its cached arrays count against the warm-integrator allowance.
_EXIT_PHASE_BYTES_PER_PIXEL = 36
_FIELD_PHASE_BYTES_PER_PIXEL = 13
_HELD_BYTES_PER_PIXEL = 14
_BLOCK_BYTES_PER_PIXEL_SUBSTRATE = 640
_BLOCK_BYTES_PER_PIXEL_SINGLE = 128
# A refracted integration runs beside the held entry (or the horizon alone): pyFAI's fiber path for total q holds
# |q|' and chi_GI' where the measured full-chi path holds fewer arrays (8.0 B per pixel more at 9.4 Mpixel; q_oop and
# the maps 0.0; probes/s4/refraction_memory.py), funded at 10; the shift's own arithmetic runs in 2^18-pixel blocks.
_REFRACTION_BYTES_PER_PIXEL = 10
#: The inverse of pyFAI's EXIF sample-orientation map of detector (x, y) (``integrate.gid._oriented_detector_xy``): the
#: sample normal's detector components from its unoriented (-sin t, cos theta cos t). The one owner, for the specular
#: check and Stitch's refraction.
UNORIENT_DETECTOR_XY = {
    1: lambda a, b: (a, b), 2: lambda a, b: (-a, b), 3: lambda a, b: (-a, -b), 4: lambda a, b: (a, -b),
    5: lambda a, b: (-b, -a), 6: lambda a, b: (b, -a), 7: lambda a, b: (b, a), 8: lambda a, b: (-b, a),
}
# The specular check (C1a) builds its masks on its search window only (a few hundred pixels) and, on a flat detector,
# solves its predicted pixel directly; a detector it must search whole holds one block of that search at a time
# (2^16 pixels, about 100 B each). Funded for the search (tests/core/test_gi_memory.py measures both paths).
_SPECULAR_BYTES_PER_PIXEL = 0
_SPECULAR_BLOCK_BYTES = (1 << 16) * 100


@dataclass(frozen=True)
class Footprint:
    """The footprint model (DESIGN §3.4): off; the unbounded sample's 1/sin(physical incidence); or a finite sample of
    length L along the beam lit by a beam of height h at the sample, a top-hat min(1/sin αi, L/h) or a Gaussian of FWHM
    h, erf(L sin αi √ln2 / h)/sin αi. Qualified regime: the beam centred on a flat sample, uniform across its width;
    a slit gap such as v1gap is not the beam height. Under another model, a beam height, sample length or profile is an
    authored inactive value: kept here, omitted from the science by ``effective`` (DESIGN §5)."""

    model: str = "off"
    beam_height_m: float | None = None
    sample_length_m: float | None = None
    profile: str = "top_hat"

    def __post_init__(self) -> None:
        if self.model not in FOOTPRINT_MODELS:
            raise _optics_error(f"unknown footprint model {self.model!r}")
        if self.profile not in BEAM_PROFILES:
            raise _optics_error(f"unknown beam profile {self.profile!r}")
        for name in ("beam_height_m", "sample_length_m"):
            value = getattr(self, name)
            if value is None and self.model != "finite":
                continue
            if (value is None or isinstance(value, bool)
                    or not isinstance(value, (int, float, np.floating, np.integer))
                    or not np.isfinite(float(value)) or float(value) <= 0.0):
                raise _optics_error("the finite footprint needs a positive finite beam height and sample length")
            object.__setattr__(self, name, float(value))

    def effective(self) -> "Footprint":
        """This footprint as science: a model other than finite carries no beam height, sample length or profile."""
        if self.model == "finite" or (self.beam_height_m is None and self.sample_length_m is None
                                      and self.profile == "top_hat"):
            return self
        return Footprint(self.model)

    def factor(self, incidence_rad: float) -> float:
        """The per-frame footprint factor at the physical incidence (dimensionless). The finite model takes its
        analytic limit at exactly zero incidence (L/h, or 2√(ln2/π)·L/h for the Gaussian); a negative, non-finite or
        right-angle incidence refuses."""
        if self.model == "off":
            return 1.0
        if self.model == "unbounded":
            alpha = float(_admitted_angles(incidence_rad, "physical incidence"))
            return float(1.0 / np.sin(alpha))
        alpha = float(incidence_rad)
        if not np.isfinite(alpha) or alpha < 0.0 or alpha >= np.pi / 2.0:
            raise _optics_error("the physical incidence must lie from 0 up to 90 degrees for the finite footprint")
        height, length = float(self.beam_height_m), float(self.sample_length_m)
        s = float(np.sin(alpha))
        if self.profile == "top_hat":
            return length / height if s == 0.0 else min(1.0 / s, length / height)
        a = length * float(np.sqrt(np.log(2.0))) / height
        from math import erf  # noqa: PLC0415
        return 2.0 * a / float(np.sqrt(np.pi)) if s == 0.0 else erf(a * s) / s

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "beam_height_m": self.beam_height_m, "sample_length_m": self.sample_length_m,
                "profile": self.profile}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Footprint":
        if not isinstance(data, Mapping) or set(data) != {"model", "beam_height_m", "sample_length_m", "profile"}:
            raise _optics_error("a footprint record has an unsupported keyset")
        return cls(model=data["model"], beam_height_m=data["beam_height_m"], sample_length_m=data["sample_length_m"],
                   profile=data["profile"])


def _flag(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise _optics_error(f"{name} must be true or false")
    return value


@dataclass(frozen=True)
class GICorrections:
    """The grazing-incidence correction spec of one Run (Int, Stitch or RSM): immutable, versioned, explicit.

    Every factor is off by default. Fresnel, absorption and refraction need the film's optics; a substrate needs a
    film thickness, and with a substrate Fresnel and absorption are one linked calculation.
    """

    film: Any = None
    film_thickness_m: float | None = None
    substrate: Any = None
    footprint: Footprint = Footprint()
    fresnel: bool = False
    absorption: bool = False
    refraction: bool = False
    specular_check: bool = False

    def __post_init__(self) -> None:
        from xrd_tools.corrections.optics import OpticalMaterial  # noqa: PLC0415
        for name in ("fresnel", "absorption", "refraction", "specular_check"):
            _flag(getattr(self, name), name)
        if not isinstance(self.footprint, Footprint):
            raise _optics_error("the footprint must be a Footprint")
        for name in ("film", "substrate"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, OpticalMaterial):
                raise _optics_error(f"the {name} must be an OpticalMaterial")
        object.__setattr__(self, "film_thickness_m", _thickness(self.film_thickness_m))
        if self.substrate is not None and self.film_thickness_m is None:
            raise _optics_error("a substrate needs a film thickness")
        if (self.substrate is not None or self.film_thickness_m is not None) and self.film is None:
            raise _optics_error("a thickness or substrate needs the film's optics")
        if (self.fresnel or self.absorption or self.refraction) and self.film is None:
            raise _optics_error("Fresnel transmission, absorption and refraction need the film's optics")
        if self.substrate is not None and self.fresnel != self.absorption:
            raise _optics_error("with a substrate, Fresnel transmission and absorption are one linked calculation")

    @property
    def optical(self) -> bool:
        """Whether an optical intensity factor (Fresnel or absorption) applies."""
        return self.fresnel or self.absorption

    @property
    def needs_exit_angles(self) -> bool:
        return self.optical or self.refraction

    @property
    def active(self) -> bool:
        """Whether any correction or the specular check is on (an inactive spec is no correction science)."""
        return self.optical or self.refraction or self.specular_check or self.footprint.model != "off"

    @property
    def needs_reference_energy(self) -> bool:
        """Whether typed optics take the acquisition energy as their reference and none is bound yet."""
        return any(material is not None and material.kind == "typed" and material.energy_policy == "acquisition"
                   and material.reference_energy_eV is None for material in (self.film, self.substrate))

    def worker_memory_bytes(self, height: int, width: int) -> int:
        """The bytes one worker needs for this spec's terms on a ``height`` x ``width`` frame, beyond its frame and
        integrator: the larger of a build's two phases and what it holds between builds (0 with no exit angles and no
        specular check: the footprint factor is one number per frame). The session's memory plan funds it per
        worker."""
        height, width = int(height), int(width)
        pixels = height * width
        specular = _SPECULAR_BYTES_PER_PIXEL * pixels + _SPECULAR_BLOCK_BYTES if self.specular_check else 0
        if not self.needs_exit_angles:
            return int(specular)
        peak = _EXIT_PHASE_BYTES_PER_PIXEL * pixels
        if self.optical:
            block = min(height, max(1, _TERMS_BLOCK_PIXELS // max(1, width))) * width
            per = _BLOCK_BYTES_PER_PIXEL_SUBSTRATE if self.substrate is not None else _BLOCK_BYTES_PER_PIXEL_SINGLE
            peak = max(peak, _FIELD_PHASE_BYTES_PER_PIXEL * pixels + per * block, _HELD_BYTES_PER_PIXEL * pixels)
        held = (_HELD_BYTES_PER_PIXEL if self.optical else 1) * pixels  # the entry, or the horizon alone
        if self.refraction:  # a refracted integration beside what the worker holds
            peak = max(peak, held + _REFRACTION_BYTES_PER_PIXEL * pixels)
        # the specular check runs after the frame's integrations, while the worker still holds its terms
        return int(max(peak, held + specular))

    def unbound(self) -> "GICorrections":
        """The authored spec of a bound one: every acquisition-default reference energy cleared (``bound``'s
        inverse; a literal reference energy is authored and stays)."""
        from dataclasses import replace  # noqa: PLC0415

        def clear(material):
            if material is None or material.kind != "typed" or material.energy_policy != "acquisition":
                return material
            return replace(material, reference_energy_eV=None)
        film, substrate = clear(self.film), clear(self.substrate)
        if film is self.film and substrate is self.substrate:
            return self
        return GICorrections(film=film, film_thickness_m=self.film_thickness_m, substrate=substrate,
                             footprint=self.footprint, fresnel=self.fresnel, absorption=self.absorption,
                             refraction=self.refraction, specular_check=self.specular_check)

    def bound(self, energy_eV: float) -> "GICorrections":
        """The spec with any acquisition-default reference energy bound once, at ``energy_eV``."""
        film = None if self.film is None else self.film.bind_reference_energy(energy_eV)
        substrate = None if self.substrate is None else self.substrate.bind_reference_energy(energy_eV)
        if film is self.film and substrate is self.substrate:
            return self
        return GICorrections(film=film, film_thickness_m=self.film_thickness_m, substrate=substrate,
                             footprint=self.footprint, fresnel=self.fresnel, absorption=self.absorption,
                             refraction=self.refraction, specular_check=self.specular_check)

    def effective(self) -> "GICorrections":
        """This spec as a Run's science: authored inactive footprint values omitted (DESIGN §5), so they join no
        identity, provenance, Append identity or record."""
        footprint = self.footprint.effective()
        if footprint is self.footprint:
            return self
        return GICorrections(film=self.film, film_thickness_m=self.film_thickness_m, substrate=self.substrate,
                             footprint=footprint, fresnel=self.fresnel, absorption=self.absorption,
                             refraction=self.refraction, specular_check=self.specular_check)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": GI_CORRECTIONS_SCHEMA, "version": GI_CORRECTIONS_VERSION,
            "film": None if self.film is None else self.film.to_dict(),
            "film_thickness_m": self.film_thickness_m,
            "substrate": None if self.substrate is None else self.substrate.to_dict(),
            "footprint": self.footprint.to_dict(),
            "fresnel": self.fresnel, "absorption": self.absorption, "refraction": self.refraction,
            "specular_check": self.specular_check,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GICorrections":
        from xrd_tools.corrections.optics import OpticalMaterial  # noqa: PLC0415
        keys = {"schema", "version", "film", "film_thickness_m", "substrate", "footprint", "fresnel", "absorption",
                "refraction", "specular_check"}
        if not isinstance(data, Mapping) or set(data) != keys:
            raise _optics_error("a GI correction record has an unsupported keyset")
        if data["schema"] != GI_CORRECTIONS_SCHEMA or data["version"] != GI_CORRECTIONS_VERSION:
            raise _optics_error("a GI correction record has an unsupported schema or version")
        return cls(
            film=None if data["film"] is None else OpticalMaterial.from_dict(data["film"]),
            film_thickness_m=data["film_thickness_m"],
            substrate=None if data["substrate"] is None else OpticalMaterial.from_dict(data["substrate"]),
            footprint=Footprint.from_dict(data["footprint"]),
            fresnel=data["fresnel"], absorption=data["absorption"], refraction=data["refraction"],
            specular_check=data["specular_check"],
        )

    def digest(self) -> str:
        """A stable identity of the spec (canonical JSON, SHA-256 hex)."""
        import hashlib  # noqa: PLC0415
        import json  # noqa: PLC0415
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bind_gi_corrections_for_target(authored: GICorrections, energy_eV: float | None, *,
                                   saved: GICorrections | None = None) -> GICorrections:
    """A target's effective spec (V2-5): bound once, when the target is created, from its admitted acquisition
    energy; on an equal-policy Append, the target's own saved binding, cross-checked against the authored spec.

    A saved binding is reused as it is (its reference energy holds for the target's new frames); one that is not this
    authored spec bound refuses. Typed optics at the acquisition energy refuse without an admitted energy.
    """
    if type(authored) is not GICorrections:
        raise TypeError("authored must be GICorrections")
    if saved is not None:
        if type(saved) is not GICorrections or saved.needs_reference_energy or saved.unbound() != authored:
            raise _optics_error("this output's saved GI corrections differ from the Run's: choose Overwrite, or "
                                "restore the settings it was reduced with")
        return saved
    if not authored.needs_reference_energy:
        return authored
    if energy_eV is None:
        raise _optics_error("typed delta and beta at the acquisition energy need the Run's X-ray energy, which is "
                            "unknown here: type their reference energy instead")
    return authored.bound(energy_eV)


@dataclass(frozen=True)
class GIFrameTerms:
    """One frame's correction terms: scalars for the record, the horizon mask and the optical factor map."""

    theta_deg: float
    tilt_deg: float
    incidence_rad: float
    energy_eV: float
    film: Any
    substrate: Any
    footprint_factor: float
    horizon: np.ndarray | None
    optical: np.ndarray | None
    depth_1e_m: float | None
    below_horizon_pixels: int

    def record(self) -> dict[str, Any]:
        """The frame's correction facts for the saved record (per-output applied state is added by the caller)."""
        def optics(constants):
            if constants is None:
                return None
            return {"delta": constants.delta, "beta": constants.beta,
                    "critical_angle_deg": float(np.degrees(constants.alpha_c_rad)), "origin": constants.origin}
        return {
            "theta_deg": self.theta_deg, "tilt_deg": self.tilt_deg,
            "incidence_deg": float(np.degrees(self.incidence_rad)), "energy_eV": self.energy_eV,
            "film": optics(self.film), "substrate": optics(self.substrate),
            "footprint_factor": self.footprint_factor, "depth_1e_m": self.depth_1e_m,
            # None: the exit angles were not evaluated (no optical factor and no refraction)
            "below_horizon_pixels": None if self.horizon is None else self.below_horizon_pixels,
        }


def gi_frame_terms(
    spec: GICorrections,
    fi: Any,
    *,
    theta_deg: float,
    tilt_deg: float,
    sample_orientation: int,
    shape: tuple[int, int],
    exit_angle_convention: str = GI_EXIT_ANGLE_CONVENTION,
    role: str = "fiber",
    energy_eV: float | None = None,
    geometry_lock: Any = None,
) -> GIFrameTerms:
    """Build one frame's terms on its fiber integrator ``fi`` (already at the frame's wavelength).

    The fiber is reset to the frame's exact pose before its q_oop is read; the optical factor is computed only on
    pixels above the horizon. Refuses, before any integration: an unphysical incidence with an active factor, the
    legacy exit-angle convention with an optical factor or refraction, and optics that do not hold at the energy.
    """
    from xrd_tools.corrections.optics import optical_constants  # noqa: PLC0415

    theta = float(np.radians(float(theta_deg)))
    tilt = float(np.radians(float(tilt_deg)))
    if not (np.isfinite(theta) and np.isfinite(tilt)):
        raise _optics_error("the GI incidence and tilt must be finite")
    incidence = physical_incidence(theta, tilt)
    _check_incidence(spec, incidence)
    if spec.needs_exit_angles and validate_gi_exit_angle_convention(exit_angle_convention) != GI_EXIT_ANGLE_CONVENTION:
        raise ValueError("GI corrections need the current exit-angle convention; a result on the legacy exit-angle "
                         "convention cannot take Fresnel, absorption or refraction")
    from contextlib import nullcontext  # noqa: PLC0415
    lock = nullcontext() if geometry_lock is None else geometry_lock
    wavelength = float(fi.wavelength)
    # the frame's admitted energy (eV) when the Run gives it: its optics and the 1 eV typed-optics boundary use that
    # value, never a wavelength round trip (V2-5); a headless frame without one takes its wavelength's energy
    energy = 1.239841984e-6 / wavelength if energy_eV is None else float(energy_eV)
    if not (np.isfinite(energy) and energy > 0.0):
        raise _optics_error("the frame's X-ray energy must be finite and positive")
    exit_angle = None
    # Only pyFAI's pose reset and unit read (and the frame's optics lookup) take the caller's geometry lock: the field
    # evaluation, the cost of a variable-angle frame, runs concurrently across workers.
    with lock:
        film = None if spec.film is None else optical_constants(spec.film, energy)
        substrate = None if spec.substrate is None else optical_constants(spec.substrate, energy)
        if spec.needs_exit_angles:
            import pyFAI.units as U  # noqa: PLC0415
            orientation = int(sample_orientation)
            unit = U.get_unit_fiber("qoop_A^-1", incident_angle=theta, tilt_angle=tilt,
                                    sample_orientation=orientation)
            fi.reset_integrator(theta, tilt, orientation)
            q_oop = np.asarray(fi.array_from_unit(tuple(shape), "center", unit), dtype=np.float64)
    if spec.needs_exit_angles:
        exit_angle = physical_exit_from_qoop(q_oop, theta_rad=theta, tilt_rad=tilt, wavelength_m=wavelength)
        del q_oop
    return _frame_terms(spec, theta_deg=theta_deg, tilt_deg=tilt_deg, incidence=incidence, exit_angle=exit_angle,
                        energy=energy, film=film, substrate=substrate, shape=tuple(shape), role=role)


#: A physical incidence at or below this (radians) is zero for the factors that need it positive: a mounting whose
#: Manual incidence its normal cannot carry reads a rounding residue (3e-19 rad measured), not an incidence.
_ZERO_INCIDENCE_RAD = 1e-9


def _check_incidence(spec: GICorrections, incidence: float) -> None:
    """Refuse a physical incidence the spec's factors do not hold at (a rounding residue of zero is zero)."""
    if (spec.needs_exit_angles or spec.footprint.model == "unbounded") and not (
            _ZERO_INCIDENCE_RAD < incidence < np.pi / 2.0):
        raise _optics_error(f"the physical incidence {np.degrees(incidence):g} deg must lie strictly between 0 and "
                            "90 degrees for a GI correction")
    if spec.footprint.model == "finite" and not (0.0 <= incidence < np.pi / 2.0):
        raise _optics_error(f"the physical incidence {np.degrees(incidence):g} deg must lie from 0 up to 90 degrees "
                            "for the finite footprint")


def _frame_terms(spec: GICorrections, *, theta_deg: float, tilt_deg: float, incidence: float,
                 exit_angle: np.ndarray | None, energy: float, film: Any, substrate: Any, shape: tuple[int, ...],
                 role: str) -> GIFrameTerms:
    """One frame's terms from its physical incidence and per-pixel physical exit angles (None without exit angles):
    the footprint factor, the horizon (exit angle at or below 0, or at or above 90 degrees) and the optical factor
    above it. ``exit_angle`` is consumed (freed here)."""
    footprint = spec.footprint.factor(incidence)
    horizon = optical = None
    below = 0
    if spec.needs_exit_angles:
        horizon = gi_horizon(exit_angle)
        below = int(np.count_nonzero(horizon))
        if spec.optical:
            optical = np.ones(tuple(shape), dtype=np.float32)
            # row blocks bound the field evaluation's transient arrays (about 1 KiB per evaluated pixel with a
            # substrate): the whole frame at once peaked at 5.4 GiB on a 3072 x 3072 detector
            rows = max(1, _TERMS_BLOCK_PIXELS // max(1, int(np.prod(shape[1:]))))
            for start in range(0, int(shape[0]), rows):
                block = slice(start, start + rows)
                eligible = ~horizon[block]
                if np.any(eligible):
                    optical[block][eligible] = film_field_factor(
                        incidence, exit_angle[block][eligible], film=film, thickness_m=spec.film_thickness_m,
                        substrate=substrate, fresnel=spec.fresnel, absorption=spec.absorption)
        del exit_angle
        horizon.setflags(write=False)
        if optical is not None:
            optical.setflags(write=False)
    depth = None
    if film is not None and 0.0 < incidence < np.pi / 2.0:
        depth = float(penetration_depth_1e(incidence, film))
    GI_TERMS_BUILDS.add(role)
    return GIFrameTerms(theta_deg=float(theta_deg), tilt_deg=float(tilt_deg), incidence_rad=incidence,
                        energy_eV=energy, film=film, substrate=substrate, footprint_factor=footprint,
                        horizon=horizon, optical=optical, depth_1e_m=depth, below_horizon_pixels=below)


def gi_horizon(exit_angle: np.ndarray) -> np.ndarray:
    """The pixels a corrected output leaves out: a physical exit angle at or below 0 (under the surface), or at or
    above 90 degrees."""
    return (exit_angle <= 0.0) | (exit_angle >= np.pi / 2.0)


def exit_angles_from_rays(rays: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Each pixel's physical exit angle asin(k_out.n) from its scattered direction ``rays`` (..., 3; any length) and the
    unit surface normal, in one lab frame (DESIGN 3.0)."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / float(np.linalg.norm(normal))
    rays = np.asarray(rays, dtype=np.float64)
    projection = rays @ normal
    projection /= np.sqrt(np.einsum("...i,...i->...", rays, rays))
    return np.arcsin(np.clip(projection, -1.0, 1.0), out=projection)


def gi_frame_terms_from_rays(
    spec: GICorrections,
    rays: np.ndarray | None,
    normal: np.ndarray,
    beam: np.ndarray,
    *,
    theta_deg: float,
    tilt_deg: float,
    energy_eV: float,
    shape: tuple[int, ...] | None = None,
    role: str = "stitch",
    geometry_lock: Any = None,
) -> GIFrameTerms:
    """One frame's terms from its own geometry (DESIGN 3.0: a native Stitch's or RSM's adapter uses the ray and the
    surface normal of its configured circles): ``rays`` (..., 3) are the pixels' scattered directions from the sample
    (any length), ``normal`` the unit surface normal and ``beam`` the incident direction, in one lab frame. The
    physical incidence is asin(-k_in.n), each pixel's physical exit asin(k_out.n); ``theta_deg`` and ``tilt_deg`` are
    the pose parameters the frame records beside them (pyFAI's, for its fiber outputs). A spec without exit angles
    (footprint only) takes ``rays`` None and the frame's ``shape``. The optics lookup takes ``geometry_lock``."""
    from contextlib import nullcontext  # noqa: PLC0415

    from xrd_tools.corrections.optics import optical_constants  # noqa: PLC0415
    normal = np.asarray(normal, dtype=np.float64)
    beam = np.asarray(beam, dtype=np.float64)
    if normal.shape != (3,) or beam.shape != (3,) or not (np.all(np.isfinite(normal)) and np.all(np.isfinite(beam))):
        raise _optics_error("the surface normal and the beam must be finite 3-vectors")
    normal = normal / float(np.linalg.norm(normal))
    beam = beam / float(np.linalg.norm(beam))
    incidence = float(np.arcsin(np.clip(-float(beam @ normal), -1.0, 1.0)))
    _check_incidence(spec, incidence)
    energy = float(energy_eV)
    if not (np.isfinite(energy) and energy > 0.0):
        raise _optics_error("the frame's X-ray energy must be finite and positive")
    if rays is None:
        if spec.needs_exit_angles or shape is None:
            raise ValueError("exit angles need the pixel rays; a footprint-only frame needs its shape")
        shape = tuple(int(n) for n in shape)
    else:
        rays = np.asarray(rays, dtype=np.float64)
        if rays.ndim < 2 or rays.shape[-1] != 3:
            raise ValueError("pixel rays must be (..., 3)")
        shape = tuple(rays.shape[:-1])
    with nullcontext() if geometry_lock is None else geometry_lock:
        film = None if spec.film is None else optical_constants(spec.film, energy)
        substrate = None if spec.substrate is None else optical_constants(spec.substrate, energy)
    exit_angle = exit_angles_from_rays(rays, normal) if spec.needs_exit_angles else None
    return _frame_terms(spec, theta_deg=theta_deg, tilt_deg=tilt_deg, incidence=incidence, exit_angle=exit_angle,
                        energy=energy, film=film, substrate=substrate, shape=shape, role=role)


def corrected_weight_faults(user_flat: np.ndarray | None, composed: np.ndarray) -> np.ndarray:
    """Pixels whose composed weight is nonpositive or not finite although the user flat there is valid."""
    composed = np.asarray(composed)
    bad = ~np.isfinite(composed) | (composed <= 0.0)
    if user_flat is not None:
        bad &= np.isfinite(np.asarray(user_flat))  # an invalid admitted flat value is already excluded
    return bad


def compose_corrected_flat(user_flat: np.ndarray | None, optical: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """The transient flat a corrected dispatch passes to pyFAI: the user flat times G (or G alone).

    Pixels already excluded (``eligible`` False, or an invalid admitted flat value) are ignored; a nonpositive or
    nonfinite composed weight on an otherwise eligible pixel refuses. The user flat is never modified.
    """
    optical = np.asarray(optical)
    composed = (np.asarray(optical, dtype=np.float32) if user_flat is None
                else np.asarray(user_flat, dtype=np.float64) * optical)
    if np.any(corrected_weight_faults(user_flat, composed) & np.asarray(eligible, dtype=bool)):
        raise ValueError("a GI correction weight is nonpositive or not finite on an admitted pixel")
    return composed


__all__ = [
    "BEAM_PROFILES",
    "FOOTPRINT_MODELS",
    "Footprint",
    "GICorrections",
    "GIFrameTerms",
    "gi_frame_terms_from_rays",
    "GI_CORRECTIONS_SCHEMA",
    "GI_REFRACTION_CONVENTION",
    "refracted_normal_sine",
    "GI_CORRECTIONS_VERSION",
    "GI_DEPTH_CRITERION",
    "GI_FIELD_MODEL",
    "GI_HORIZON_POLICY",
    "GI_TERMS_BUILDS",
    "compose_corrected_flat",
    "corrected_weight_faults",
    "gi_frame_terms",
    "GICorrectionStack",
    "GISettings",
    "GI_EXIT_ANGLE_CONVENTION",
    "LEGACY_GI_EXIT_ANGLE_CONVENTION",
    "absorption_path",
    "film_absorption",
    "film_field",
    "film_field_factor",
    "film_reflectivity",
    "footprint_weight",
    "fresnel_transmission",
    "fresnel_transmission_sq",
    "passive_q",
    "penetration_depth_1e",
    "physical_exit_angle_from_qoop",
    "physical_exit_from_qoop",
    "physical_incidence",
    "refracted_angle",
    "sample_normal",
    "scattering_depth",
    "validate_gi_exit_angle_convention",
]
